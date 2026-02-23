# LLM Playground

A from-scratch GPT implementation in PyTorch for experimenting with language model training. Trained on Shakespeare by default, but works with any plain text corpus.

## Files

| File | Description |
|---|---|
| `gpt.py` | Main training script — GPT model definition, training loop, text generation |
| `tokenization.py` | Character-level and word-level tokenizers |
| `inputs/shakespeare.txt` | Training corpus (Shakespeare) |
| `logs/training_*.log` | Timestamped logs from each training run |
| `misc/softmax.py` | Standalone softmax exploration/scratch script |
| `misc/test_gpt.py` | Pytest unit tests for `get_batch` |

## Requirements

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124  # CUDA 12.4 (GPU)
pip install tqdm pytest
```

> For CPU-only: `pip install torch tqdm pytest`

## Usage

```bash
python gpt.py
```

Training logs are automatically saved to a timestamped file (`training_YYYYMMDD_HHMMSS.log`).

## Configuration

Edit the top of `gpt.py` to change hyperparameters:

```python
tokenizer     = 'char'   # 'char' (character-level) or 'word' (word-level)

batch_size    = 64
block_size    = 256      # context length
max_iters     = 5000
learning_rate = 3e-4
n_embd        = 384      # embedding dimension
n_head        = 6        # attention heads
n_layer       = 6        # transformer blocks
dropout       = 0.2
```

## Tokenizers

| Mode | Vocab size | Token unit | Output quality |
|---|---|---|---|
| `char` | ~65 | single character | learns spelling and structure |
| `word` | ~25k | word / punctuation / whitespace | learns meaning and style |

Word-level produces more coherent text but has a larger embedding table and requires more memory.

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

## Running Tests

```bash
pytest test_gpt.py -v
```
