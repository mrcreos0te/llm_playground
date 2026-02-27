import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
import io
import math
import time
import json
import random
import hashlib
import torch
import torch.nn.functional as F
from tqdm import tqdm
from bpe import BPETokenizer
from model import GPTLanguageModel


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


os.makedirs("logs", exist_ok=True)
_log_path = f"logs/finetune_{time.strftime('%Y%m%d_%H%M%S')}.log"
sys.stdout = Tee(_log_path)
print(f"Log file: {_log_path}")
print(f"Run started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()


# ── Configuration ─────────────────────────────────────────────────────────────

# Pretrained model checkpoint to fine-tune
pretrained_path = "models/gpt_20260227_160038_bpe_vs5000_loss2.9092.pt"

# Architecture must exactly match the pretrained model
n_embd     = 384
n_head     = 6
n_layer    = 12
block_size = 256
dropout    = 0.1   # slightly lower than pretraining

# Tokenizer (must be the same corpus/vocab that was used during pretraining)
tokenizer_corpus = "inputs/modern/modern_corpus.txt"
bpe_vocab_size   = 5000

# Fine-tuning data
data_path = "inputs/modern/galsworthy_plays_pairs.jsonl"

# Fine-tuning hyperparameters
batch_size    = 16
max_iters     = 2000
eval_interval = 200
learning_rate = 3e-5     # much lower than pretraining (3e-4)
min_lr        = 3e-6
warmup_iters  = 100
weight_decay  = 0.01
adam_beta2    = 0.95
eval_iters    = 40
val_fraction  = 0.1      # fraction of pairs held out for validation

# Early stopping
early_stopping_patience  = 3
early_stopping_min_delta = 0.001  # minimum relative val loss drop

# Dialogue format markers (prompt and completion are separated by SEP; END marks generation stop)
SEP = "\n### Response:\n"
END = "\n### End\n"

# Misc
save_model = True
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)

# ─────────────────────────────────────────────────────────────────────────────


def silent_encode(encode_fn, text: str) -> list:
    """Call BPETokenizer encode without its progress prints flooding output."""
    _saved = sys.stdout
    sys.stdout = io.StringIO()
    try:
        return encode_fn(text)
    finally:
        sys.stdout = _saved


def silent_decode(decode_fn, ids: list) -> str:
    """Call BPETokenizer decode without its progress prints flooding output."""
    _saved = sys.stdout
    sys.stdout = io.StringIO()
    try:
        return decode_fn(ids)
    finally:
        sys.stdout = _saved


# ── Load tokenizer ────────────────────────────────────────────────────────────

with open(tokenizer_corpus, 'r', encoding='utf-8') as f:
    _corpus = f.read()
_corpus_hash = hashlib.md5(_corpus.encode()).hexdigest()[:8]
_bpe_cache = f"tokenizers/bpe_{_corpus_hash}_{bpe_vocab_size}.pkl"
if not os.path.exists(_bpe_cache):
    raise FileNotFoundError(f"BPE cache not found: {_bpe_cache}\n"
                            "Run gpt.py first to build the tokenizer.")
print(f"Loading BPE tokenizer from: {_bpe_cache}")
_bpe = BPETokenizer.load(_bpe_cache)
encode = _bpe.encode_fast
decode = _bpe.decode
vocab_size = bpe_vocab_size

# Encode dialogue format markers
sep_ids = silent_encode(encode, SEP)
end_ids = silent_encode(encode, END)
print(f"Dialogue markers:  SEP={SEP!r} -> {len(sep_ids)} tokens  |  END={END!r} -> {len(end_ids)} tokens")


# ── Load dialogue pairs ───────────────────────────────────────────────────────

with open(data_path, 'r', encoding='utf-8') as f:
    pairs = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(pairs)} dialogue pairs from {data_path}")


# ── Build fine-tuning dataset ─────────────────────────────────────────────────

def prepare_samples(pairs: list) -> list:
    """
    Convert dialogue pairs into (input_ids, label_ids) tensors.

    Each sample is formatted as:
        <prompt tokens> <SEP tokens> <completion tokens> <END tokens>

    The label tensor mirrors the input but uses -100 (ignored by cross_entropy)
    for prompt positions and padding, so loss is computed only on the
    completion (and END marker).
    """
    samples = []
    skipped = 0
    for pair in pairs:
        prompt_ids     = silent_encode(encode, pair['prompt'])
        completion_ids = silent_encode(encode, pair['completion'])

        seq = prompt_ids + sep_ids + completion_ids + end_ids

        if len(seq) < 2:
            skipped += 1
            continue

        # If the full sequence exceeds block_size+1, trim the prompt from the
        # front so the completion is always preserved.
        if len(seq) > block_size + 1:
            excess = len(seq) - (block_size + 1)
            prompt_ids = prompt_ids[excess:]
            if len(prompt_ids) < 1:
                skipped += 1
                continue
            seq = prompt_ids + sep_ids + completion_ids + end_ids

        if len(seq) > block_size + 1:
            skipped += 1
            continue

        # Pad to block_size + 1 so we can slice off x and y
        pad_len    = (block_size + 1) - len(seq)
        seq_padded = seq + [0] * pad_len

        x     = torch.tensor(seq_padded[:-1], dtype=torch.long)
        y_raw = list(seq_padded[1:])

        # Mask prompt positions in labels (-100 → ignored by F.cross_entropy)
        prompt_end = len(prompt_ids)
        labels = [-100] * prompt_end + y_raw[prompt_end:]

        # Mask padding positions too
        content_len = len(seq) - 1  # number of real (non-pad) label positions
        for i in range(content_len, block_size):
            labels[i] = -100

        y = torch.tensor(labels, dtype=torch.long)
        samples.append((x, y))

    if skipped:
        print(f"  Skipped {skipped} pairs (too long or too short)")
    return samples


print("Tokenising dataset...")
all_samples = prepare_samples(pairs)
print(f"  {len(all_samples)} usable samples")

random.shuffle(all_samples)
val_n        = max(1, int(len(all_samples) * val_fraction))
val_samples  = all_samples[:val_n]
train_samples = all_samples[val_n:]
print(f"  Train: {len(train_samples)}  |  Val: {len(val_samples)}")
print()


# ── Batch sampler ─────────────────────────────────────────────────────────────

def get_batch(split: str):
    samples = train_samples if split == 'train' else val_samples
    idx = random.sample(range(len(samples)), min(batch_size, len(samples)))
    x_batch = torch.stack([samples[i][0] for i in idx]).to(device)
    y_batch = torch.stack([samples[i][1] for i in idx]).to(device)
    return x_batch, y_batch


# ── Load pretrained model ─────────────────────────────────────────────────────

print(f"Building model (l={n_layer} h={n_head} e={n_embd} block={block_size})...")
model = GPTLanguageModel(vocab_size, n_embd, block_size, n_head, n_layer, dropout, device)

if not os.path.exists(pretrained_path):
    raise FileNotFoundError(f"Pretrained model not found: {pretrained_path}")
print(f"Loading pretrained weights from: {pretrained_path}")
state_dict = torch.load(pretrained_path, map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Device: {device.upper()}  |  Parameters: {n_params/1e6:.2f}M")
if device == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
print()

use_amp = device == 'cuda'
scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)


# ── LR schedule ───────────────────────────────────────────────────────────────

def get_lr(it: int) -> float:
    if it < warmup_iters:
        return learning_rate * it / max(1, warmup_iters)
    decay_ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


# ── Loss estimation ───────────────────────────────────────────────────────────

@torch.no_grad()
def estimate_loss() -> dict:
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(split)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                logits, _ = model(x, targets=None)
                B, T, C = logits.shape
                loss = F.cross_entropy(logits.view(B * T, C), y.view(B * T), ignore_index=-100)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


# ── Completion generation ─────────────────────────────────────────────────────

def generate_completion(prompt_str: str, max_new: int = 150) -> str:
    """Given a prompt string, generate the model's completion."""
    model.eval()
    prompt_ids = silent_encode(encode, prompt_str) + sep_ids
    if len(prompt_ids) > block_size:
        prompt_ids = prompt_ids[-block_size:]
    ctx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = []
    with torch.no_grad():
        for _ in range(max_new):
            ctx_cond = ctx[:, -block_size:]
            logits, _ = model(ctx_cond)
            logits   = logits[:, -1, :]
            probs    = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            tok_id   = next_tok.item()
            generated.append(tok_id)
            ctx = torch.cat([ctx, next_tok], dim=1)
            # stop when END marker is fully generated
            if len(generated) >= len(end_ids) and generated[-len(end_ids):] == end_ids:
                generated = generated[:-len(end_ids)]
                break
    model.train()
    return silent_decode(decode, generated)


# ── Optimizer ─────────────────────────────────────────────────────────────────

_decay_params   = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
_nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
print(f"Optimizer: AdamW  lr={learning_rate:.0e}→{min_lr:.0e}  wd={weight_decay}  β₂={adam_beta2}")
print(f"  decay: {len(_decay_params)} tensors ({sum(p.numel() for p in _decay_params)/1e6:.2f}M params)")
print(f"  no-decay: {len(_nodecay_params)} tensors ({sum(p.numel() for p in _nodecay_params)/1e6:.2f}M params)")
optimizer = torch.optim.AdamW(
    [{'params': _decay_params,   'weight_decay': weight_decay},
     {'params': _nodecay_params, 'weight_decay': 0.0}],
    lr=learning_rate, betas=(0.9, adam_beta2))


# ── Training loop ─────────────────────────────────────────────────────────────

train_start     = time.time()
pbar            = tqdm(range(max_iters), desc="Fine-tuning", unit="iter")
best_val_loss   = float('inf')
prev_val_loss   = None
patience_counter = 0
stop_reason     = None
_eval_steps, _train_losses, _val_losses = [], [], []

for it in pbar:

    lr = get_lr(it)
    for pg in optimizer.param_groups:
        pg['lr'] = lr

    if it % eval_interval == 0 or it == max_iters - 1:
        losses  = estimate_loss()
        elapsed = time.time() - train_start
        val_drop_str = (f"  val_drop={((prev_val_loss - losses['val']) / prev_val_loss):+.2%}"
                        if prev_val_loss is not None else "")
        print(f"\nstep {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
              f"{val_drop_str}  lr={lr:.2e}  [{elapsed:.1f}s]")

        # Sample generation from the first pair in the dataset
        _sample_prompt = pairs[0]['prompt']
        _completion    = generate_completion(_sample_prompt)
        print(f"  Prompt:   {_sample_prompt[:80]!r}")
        print(f"  Expected: {pairs[0]['completion'][:80]!r}")
        print(f"  Got:      {_completion[:80]!r}")

        prev_val_loss = losses['val']
        _eval_steps.append(it)
        _train_losses.append(losses['train'])
        _val_losses.append(losses['val'])

        # Early stopping: check for meaningful improvement
        relative_drop = (best_val_loss - losses['val']) / best_val_loss
        if relative_drop > early_stopping_min_delta:
            best_val_loss    = losses['val']
            patience_counter = 0
        else:
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
            patience_counter += 1
            print(f"  Flat val loss {patience_counter}/{early_stopping_patience} evals "
                  f"(best: {best_val_loss:.4f}, drop: {relative_drop:+.4%}, min: {early_stopping_min_delta:.4%})")
            if patience_counter >= early_stopping_patience:
                stop_reason = (f"val loss flat for {early_stopping_patience} consecutive evals "
                               f"(relative drop {relative_drop:.4%} < {early_stopping_min_delta:.4%})")
                break

    # Training step
    xb, yb = get_batch('train')
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
        logits, _ = model(xb, targets=None)
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), yb.view(B * T), ignore_index=-100)

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

if stop_reason:
    print(f"\nEarly stopping triggered: {stop_reason}")
else:
    print(f"\nFine-tuning completed all {max_iters} iterations")

total_time = time.time() - train_start
print(f"Total training time: {total_time:.1f}s ({total_time/60:.1f} min)")

if save_model:
    os.makedirs("models", exist_ok=True)
    _model_path = (f"models/finetune_{time.strftime('%Y%m%d_%H%M%S')}"
                   f"_bpe_vs{vocab_size}_l{n_layer}_h{n_head}_e{n_embd}"
                   f"_loss{best_val_loss:.4f}.pt")
    torch.save(model.state_dict(), _model_path)
    print(f"Model saved to: {_model_path}")

# ── Final generation examples ─────────────────────────────────────────────────

print("\n--- Final generation examples ---")
for pair in random.sample(pairs, min(5, len(pairs))):
    completion = generate_completion(pair['prompt'])
    print(f"Prompt:   {pair['prompt'][:100]!r}")
    print(f"Expected: {pair['completion'][:100]!r}")
    print(f"Got:      {completion[:100]!r}")
    print()

print(f"Run finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
sys.stdout.close()
sys.stdout = sys.stdout.terminal
