# LLM Playground

A from-scratch GPT implementation in PyTorch for experimenting with language model pre-training and fine-tuning on large text corpora.

## Files

| File | Description |
|---|---|
| `gpt.py` | Main pre-training script — data loading, training loop, evaluation, text generation |
| `model.py` | GPT model definition (`GPTLanguageModel`, `Block`, `MultiHeadAttention`, etc.) |
| `bpe.py` | Byte-pair encoding (BPE) tokenizer with training and fast encoding |
| `tokenization.py` | Character-level and word-level tokenizers |
| `fine_tune.py` | Fine-tuning script — loads a pre-trained checkpoint and continues training on a smaller corpus |
| `extract_dialogues.py` | Extracts dialogue lines from prose for fine-tuning datasets |
| `plots.py` | Training diagnostics — token distribution and loss curves |
| `inputs/reference/` | Pre-training corpus (~163 MB of Victorian prose, history, encyclopaedias) |
| `inputs/modern/` | Modern prose corpus used for BPE tokenizer training and fine-tuning |
| `logs/training_*.log` | Timestamped logs from each training run |
| `plots/` | Auto-generated plots from each run |

## Requirements

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124  # CUDA 12.4 (GPU)
pip install tqdm pytest
```

> For CPU-only: `pip install torch tqdm pytest`

## Usage

```bash
python gpt.py        # pre-train from scratch
python fine_tune.py  # fine-tune a saved checkpoint
```

Training logs are automatically saved to `logs/training_YYYYMMDD_HHMMSS.log`.

## Configuration

Edit the top of `gpt.py` to change hyperparameters:

```python
tokenizer          = 'bpe'   # 'char', 'word', or 'bpe'
bpe_vocab_size     = 5000

batch_size         = 32
accumulation_steps = 2        # effective batch = batch_size × accumulation_steps
block_size         = 256      # context length
max_iters          = 15000
learning_rate      = 3e-4
warmup_iters       = 750      # linear LR warmup
min_lr             = 3e-5     # cosine decay floor
n_embd             = 512
n_head             = 8
n_layer            = 12
dropout            = 0.2

gradient_checkpointing = False  # trade ~33% speed for lower VRAM usage
save_model             = True
dry_run                = False  # build model and print param count, then exit
```

## Tokenizers

| Mode | Vocab size | Token unit | Notes |
|---|---|---|---|
| `char` | ~65 | single character | minimal memory, slowest learning |
| `word` | ~25k | word / punctuation | large embedding table |
| `bpe` | configurable | subword units | best trade-off; cached after first training |

BPE tokenizer state is cached to `tokenizers/` (keyed by corpus hash + vocab size) and reloaded automatically on subsequent runs.

## Model Architecture

Standard decoder-only Transformer (GPT-style):

```
token embedding + position embedding
        ↓
  N × Transformer Block
    ├── LayerNorm
    ├── Multi-Head Self-Attention  (causal mask)
    ├── LayerNorm
    └── FeedForward  (4× expansion, ReLU)
        ↓
  Final LayerNorm → Linear → logits (vocab_size)
```

## Training Features

- **Mixed precision** — `bfloat16` autocast on CUDA via `torch.cuda.amp`
- **Gradient accumulation** — configurable micro-step accumulation
- **Cosine LR decay** with linear warmup
- **Early stopping** — halts on flat validation loss or runaway train/val gap
- **Gradient checkpointing** — recomputes activations on backward pass to reduce VRAM
- **Model checkpointing** — saves `.pt` weights to `models/` after training
