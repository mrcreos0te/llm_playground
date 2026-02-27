import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import math
import time
import hashlib
import torch
from tqdm import tqdm
from tokenization import build_char_tokenizer, build_tokenizer
from bpe import BPETokenizer
from model import GPTLanguageModel
import plots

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
batch_size = 32 # how many independent sequences will we process in parallel?
accumulation_steps = 2
block_size = 256 # what is the maximum context length for predictions?
max_iters = 15000
eval_interval = 500 # evaluate every N iterations
learning_rate = 3e-4
warmup_iters = 750       # linear warmup: lr ramps from 0 → learning_rate over this many steps
min_lr = 3e-5            # cosine decay floor (~10% of peak lr)
weight_decay = 0.0       # weight decay applied to 2D weight matrices only (not biases/norms)
adam_beta2 = 0.99        # AdamW β₂; 0.95 gives faster adaptation than default 0.999
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200  # number of batches to average for loss estimation
n_embd = 512 # embedding dimension
n_head = 8
n_layer = 12
dropout = 0.2
# early stopping
early_stopping_patience = 2      # stop after this many evals with no meaningful improvement
early_stopping_min_delta = 0.001 # minimum *relative* val loss drop to count as meaningful (e.g. 0.001 = 0.1%)
overfit_gap_threshold   = 2    # also stop if val_loss - train_loss exceeds this
# model saving
save_model = True             # save model weights after training
# verbose mode
verbose = True                # generate educational plots during tokenization and training
# dry run
dry_run = False               # build model and print parameter count, then exit without training
# ------------

torch.manual_seed(1337)

with open('inputs/modern/modern_corpus.txt', 'r', encoding='utf-8') as f:
    text_tokenizer = f.read()

with open('inputs/reference/reference_corpus_4.txt', 'r', encoding='utf-8') as f:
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

if verbose:
    plots.plot_token_distribution(data, vocab_size, tokenizer)

def gpu_mem_str():
    if device == 'cuda':
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        return f"  gpu={alloc:.1f}/{reserved:.1f}GB"
    return ""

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

def get_lr(it):
    # 1) linear warmup from 0 → learning_rate
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    # 2) cosine decay from learning_rate → min_lr
    decay_ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

@torch.no_grad() # Disables gradient computation during this function
def estimate_loss():
    out = {}
    model.eval() # Switches the model to evaluation mode. This disables things like dropout so the model behaves deterministically during evaluation
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters): # Gets 200 random batches using get_batch
            X, Y = get_batch(split)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                logits, loss = model(X, Y)
            losses[k] = loss.item() # for each random batch we store a loss
        out[split] = losses.mean() # we average loss over all batches
    model.train() # switch back to train mode
    return out

print("Building model...")
model = GPTLanguageModel(vocab_size, n_embd, block_size, n_head, n_layer, dropout, device)
print(f"Moving model to {device.upper()}...")
m = model.to(device)

# --- device info ---
print(f"Device: {device.upper()}")
if device == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB total  |  {torch.cuda.memory_allocated() / 1e9:.1f}/{torch.cuda.memory_reserved() / 1e9:.1f} GB allocated/reserved")
else:
    print("  (no CUDA GPU found, running on CPU — training will be slow)")
n_params = sum(p.numel() for p in m.parameters())
tokens_per_param = len(data) / n_params
print(f"Parameters: {n_params/1e6:.2f}M  |  Tokens/param: {tokens_per_param:.2f}  (Chinchilla optimal ~20)")
print(f"Hyperparameters: layers={n_layer}, heads={n_head}, embd={n_embd}, block={block_size}, batch={batch_size}")
print(f"Tokenizer: {tokenizer}  |  Vocab size: {vocab_size}  |  Dataset: {len(data):,} tokens  (train: {len(train_data):,}, val: {len(val_data):,})")
print()

if dry_run:
    print("Dry run complete — exiting without training.")
    sys.stdout.close()
    sys.stdout = sys.stdout.terminal
    sys.exit(0)

# create a PyTorch optimizer — weight decay on 2D weight matrices only, not biases/norms
_decay_params   = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
_nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
print(f"Optimizer: AdamW  β₂={adam_beta2}  |  weight_decay={weight_decay} on {len(_decay_params)} tensors ({sum(p.numel() for p in _decay_params)/1e6:.2f}M params)  |  no decay on {len(_nodecay_params)} tensors ({sum(p.numel() for p in _nodecay_params)/1e6:.2f}M params)")
print(f"LR schedule: warmup {warmup_iters} iters → cosine decay  peak={learning_rate:.0e}  floor={min_lr:.0e}")
optimizer = torch.optim.AdamW(
    [{'params': _decay_params,   'weight_decay': weight_decay},
     {'params': _nodecay_params, 'weight_decay': 0.0}],
    lr=learning_rate, betas=(0.9, adam_beta2))
use_amp = device == 'cuda'
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

train_start = time.time()
pbar = tqdm(range(max_iters), desc="Training", unit="iter")

best_val_loss = float('inf')
prev_val_loss = None
patience_counter = 0
stop_reason = None
_eval_steps, _train_losses, _val_losses = [], [], []

for iter in pbar:

    # update learning rate
    lr = get_lr(iter)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        elapsed = time.time() - train_start
        gap = losses['val'] - losses['train']
        val_drop_str = f"  val_drop={((prev_val_loss - losses['val']) / prev_val_loss):+.2%}" if prev_val_loss is not None else ""
        print(f"\nstep {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}  gap={gap:+.4f}{val_drop_str}  lr={lr:.2e}  [{elapsed:.1f}s elapsed]{gpu_mem_str()}")
        model.eval()
        with torch.no_grad():
            _ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
            _sample = decode(m.generate(_ctx, max_new_tokens=256)[0].tolist())
        model.train()
        print(f"  Sample: {_sample!r}")
        prev_val_loss = losses['val'].item()
        _eval_steps.append(iter)
        _train_losses.append(losses['train'].item())
        _val_losses.append(losses['val'].item())

        # early stopping: check for meaningful improvement
        relative_drop = (best_val_loss - losses['val']) / best_val_loss
        if relative_drop > early_stopping_min_delta:
            best_val_loss = losses['val']
            patience_counter = 0
        else:
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']  # track true best even if drop is too small
            patience_counter += 1
            print(f"  Flat val loss for {patience_counter}/{early_stopping_patience} evals "
                  f"(best: {best_val_loss:.4f}, relative drop: {relative_drop:+.4%}, min: {early_stopping_min_delta:.4%})")
            if patience_counter >= early_stopping_patience:
                stop_reason = f"val loss flat for {early_stopping_patience} consecutive evals (relative drop {relative_drop:.4%} < {early_stopping_min_delta:.4%})"
                break

        # early stopping: check for dramatic overfitting
        if gap > overfit_gap_threshold:
            stop_reason = f"overfit gap {gap:.4f} exceeded threshold {overfit_gap_threshold}"
            break

    # sample a batch of data
    # xb, yb = get_batch('train')

    

    # evaluate the loss
    # sample and accumulate gradients over micro-steps
    optimizer.zero_grad(set_to_none=True)
    for micro_step in range(accumulation_steps):
        xb, yb = get_batch('train')
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            logits, loss = model(xb, yb)
        loss = loss / accumulation_steps
        scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

if stop_reason:
    print(f"\nEarly stopping triggered: {stop_reason}")
else:
    print(f"\nTraining completed all {max_iters} iterations")

if verbose:
    plots.plot_loss_curves(_eval_steps, _train_losses, _val_losses, tokenizer, overfit_gap_threshold)

total_time = time.time() - train_start
print(f"Total training time: {total_time:.1f}s ({total_time/60:.1f} min)")

if save_model:
    os.makedirs("models", exist_ok=True)
    _model_path = f"models/kruk_{time.strftime('%Y%m%d_%H%M%S')}_{n_params/1e6:.1f}M_{tokenizer}_vs{vocab_size}_l{n_layer}_h{n_head}_e{n_embd}_b{block_size}_lr{learning_rate:.0e}_loss{best_val_loss:.4f}.pt"
    torch.save(model.state_dict(), _model_path)
    print(f"Model saved to: {_model_path}")

# generate from the model
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))

print(f"\nRun finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
sys.stdout.close()
sys.stdout = sys.stdout.terminal