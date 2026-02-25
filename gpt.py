import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import time
import hashlib
import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm
from tokenization import build_char_tokenizer, build_tokenizer
from bpe import BPETokenizer

class Tee:
    """Duplicates stdout to both the console and a log file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, 'w', encoding='utf-8')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()

_log_path = f"logs/training_{time.strftime('%Y%m%d_%H%M%S')}.log"
sys.stdout = Tee(_log_path)
print(f"Log file: {_log_path}")
print(f"Run started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()

# tokenizer: 'char' for character-level, 'word' for word-level, 'bpe' for BPE
tokenizer = 'bpe'
bpe_vocab_size = 5000 # only used when tokenizer == 'bpe'

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 500 # evaluate every N iterations
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200  # number of batches to average for loss estimation
n_embd = 384 # embedding dimension
n_head = 6
n_layer = 6
dropout = 0.2
# early stopping
early_stopping_patience = 2   # stop after this many evals with no improvement
overfit_gap_threshold   = 2 # also stop if val_loss - train_loss exceeds this
# ------------

torch.manual_seed(1337)

with open('inputs/tokenizer_corpus.txt', 'r', encoding='utf-8') as f:
    text_tokenizer = f.read()

with open('inputs/elizabethan_corpus_3.txt', 'r', encoding='utf-8') as f:
    text = f.read()

if tokenizer == 'word':
    encode, decode, vocab_size = build_tokenizer(text)
elif tokenizer == 'bpe':
    _corpus_hash = hashlib.md5(text_tokenizer.encode()).hexdigest()[:8]
    _bpe_cache = f"tokenizers/bpe_{_corpus_hash}_{bpe_vocab_size}.pkl"
    os.makedirs("tokenizers", exist_ok=True)
    if os.path.exists(_bpe_cache):
        print(f"Loading BPE tokenizer from cache: {_bpe_cache}")
        _bpe = BPETokenizer.load(_bpe_cache)
    else:
        _bpe = BPETokenizer()
        _bpe.train(text_tokenizer, bpe_vocab_size)
        _bpe.save(_bpe_cache)
        print(f"BPE tokenizer saved to: {_bpe_cache}")
    encode, decode, vocab_size = _bpe.encode_fast, _bpe.decode, bpe_vocab_size
else: # 'char'
    encode, decode, vocab_size = build_char_tokenizer(text)

# Train and validation splits
_encoded = encode(text)
print("Converting tokens to tensor...")
data = torch.tensor(_encoded, dtype=torch.long)
del _encoded
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    # we generate random int 1dim tensor with size of batch_size - those are starting positions for each context
    # then we create a tensor by stacking consecutive tokens (context length) using starting positions from ix;  
    # y has a i+1 shift as a target is the next token
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) #target is the next token, that is why i+1
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad() # Disables gradient computation during this function
def estimate_loss():
    out = {}
    model.eval() # Switches the model to evaluation mode. This disables things like dropout so the model behaves deterministically during evaluation
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters): # Gets 200 random batches using get_batch
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item() # for each random batch we store a loss
        out[split] = losses.mean() # we average loss over all batches
    model.train() # switch back to train mode
    return out

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False) # n_embd - input; #head_size - output
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) # lower triangle matrix mask used in self attention so token can only attend to past positions

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # input of size (batch, time-step, channels)
        # output of size (batch, time-step, head size)
        # head_size - the dimension of head's k/q/v vectors
        # if embedding dim C=64 and n_head=4, then each head works in head_size=16 dimensional space
        '''
        C = 64
         ┌── head0: hs=16
         ├── head1: hs=16
         ├── head2: hs=16
         └── head3: hs=16
              4 * 16 = 64

        '''
        B,T,C = x.shape # B - batch size; T - time - sequence length; C - channels - embedding dimension per token
        '''
        x (B, T, C)

        B=3, T=4, C=2 (tiny example):

        batch0: [[0.1, 0.2],   ← token0's embedding
                [0.5, 0.3],   ← token1's embedding
                [0.2, 0.8],   ← token2's embedding
                [0.4, 0.1]]   ← token3's embedding

        batch1: [[...],
                ...]]

        batch2: [[...],
                ...]]

        '''
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        # compute attention scores ("affinities")
        '''we create tokens map how much token i want to attend to token j?
        we transpose last 2 dimensions so B is untouched - transpose happens independently for each batch
        '''
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        '''we slice the lower triangle mask to the sequence length, since it can be lower than block size
        than we do element wise comarison (==0) so the lower triangle is false. 
        [[F, T, T, T],
        [F, F, T, T],
        [F, F, F, T],
        [F, F, F, F]]
        than we fill the mask with -inf (-inf gives 0 after softmax)
        [[0.1, -inf, -inf, -inf],  # token 0 can only see itself
        [0.3,  0.1, -inf, -inf],  # token 1 can see tokens 0-1
        ...]
        '''
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        # we apply softmax so each row sum to 1:
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out
    
class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)]) # ModuleList - pyTorch wrapper for a list
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # we concatenate weights from all heads
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out)) # dropout is a regularization technique - prewents overfitting
        return out
    
class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity  - feed forward processes each token individually across embedding dimension"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
    
class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    # residual connection - it solves vanishing gradient problem 
    # in the backpropagation there is dx/dx, so we add 1, so the total gradient is not extremely small
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
    
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # better init, not covered in the original GPT video, but important, will cover in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
    
print("Building model...")
model = GPTLanguageModel()
print(f"Moving model to {device.upper()}...")
m = model.to(device)

# --- device info ---
print(f"Device: {device.upper()}")
if device == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("  (no CUDA GPU found, running on CPU — training will be slow)")
print(f"Parameters: {sum(p.numel() for p in m.parameters())/1e6:.2f}M")
print(f"Hyperparameters: layers={n_layer}, heads={n_head}, embd={n_embd}, block={block_size}, batch={batch_size}")
print(f"Tokenizer: {tokenizer}  |  Vocab size: {vocab_size}  |  Dataset: {len(data):,} tokens  (train: {len(train_data):,}, val: {len(val_data):,})")
print()

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

train_start = time.time()
pbar = tqdm(range(max_iters), desc="Training", unit="iter")

best_val_loss = float('inf')
patience_counter = 0
stop_reason = None

for iter in pbar:

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        elapsed = time.time() - train_start
        gap = losses['val'] - losses['train']
        print(f"\nstep {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}  gap={gap:+.4f}  [{elapsed:.1f}s elapsed]")

        # early stopping: check for improvement
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  No improvement for {patience_counter}/{early_stopping_patience} evals (best val loss: {best_val_loss:.4f})")
            if patience_counter >= early_stopping_patience:
                stop_reason = f"val loss stalled for {early_stopping_patience} consecutive evals"
                break

        # early stopping: check for dramatic overfitting
        if gap > overfit_gap_threshold:
            stop_reason = f"overfit gap {gap:.4f} exceeded threshold {overfit_gap_threshold}"
            break

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    pbar.set_postfix(loss=f"{loss.item():.4f}")

if stop_reason:
    print(f"\nEarly stopping triggered: {stop_reason}")
else:
    print(f"\nTraining completed all {max_iters} iterations")

total_time = time.time() - train_start
print(f"Total training time: {total_time:.1f}s ({total_time/60:.1f} min)")

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))

print(f"\nRun finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
sys.stdout.close()
sys.stdout = sys.stdout.terminal