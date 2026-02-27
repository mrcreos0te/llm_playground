"""
Educational plots for tokenization and training.
Called from gpt.py when verbose=True.
All plots are saved to the plots/ directory.
"""
import os
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def _save(fig, name):
    os.makedirs("plots", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"plots/{name}_{ts}.png"
    fig.savefig(path, bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"  Plot saved: {path}")


def plot_token_distribution(data, vocab_size, tokenizer_name):
    """
    Two panels:
      Left  — histogram of per-token frequencies (how evenly the vocab is used)
      Right — cumulative coverage curve (how many tokens cover 80/90/99% of text)

    A steep left histogram means a few tokens dominate (typical for word/BPE tokenizers).
    The coverage curve shows how much of the vocabulary is actually useful.
    """
    import torch
    print("Plotting token distribution...")

    counts = torch.bincount(data.cpu(), minlength=vocab_size).numpy()
    nonzero = counts[counts > 0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Token distribution — {tokenizer_name} tokenizer  "
        f"(vocab={vocab_size:,}, {len(nonzero):,} tokens used)",
        fontsize=12, fontweight='bold'
    )

    # --- Left: frequency histogram ---
    ax = axes[0]
    ax.hist(nonzero, bins=60, color='steelblue', edgecolor='none', alpha=0.85)
    ax.set_yscale('log')
    ax.set_xlabel("Occurrences of a token in the corpus")
    ax.set_ylabel("Number of tokens (log scale)")
    ax.set_title("How evenly is the vocabulary used?")
    ax.annotate(
        "A long left tail means rare tokens exist\nbut contribute little to the corpus.",
        xy=(0.97, 0.95), xycoords='axes fraction', ha='right', va='top',
        fontsize=8, color='dimgray',
        bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.7)
    )

    # --- Right: vocabulary coverage curve ---
    ax = axes[1]
    sorted_counts = np.sort(counts)[::-1]
    cumulative = np.cumsum(sorted_counts) / sorted_counts.sum() * 100
    ax.plot(range(1, len(cumulative) + 1), cumulative, color='steelblue', linewidth=1.5)

    for pct, color in [(80, 'green'), (90, 'orange'), (99, 'red')]:
        idx = int(np.searchsorted(cumulative, pct)) + 1
        ax.axhline(pct, color=color, linestyle='--', linewidth=0.9, alpha=0.7)
        ax.axvline(idx, color=color, linestyle='--', linewidth=0.9, alpha=0.7)
        ax.annotate(
            f"{pct}% covered\nby {idx:,} tokens",
            xy=(idx, pct), xytext=(idx + vocab_size * 0.03, pct - 8),
            fontsize=7.5, color=color,
            arrowprops=dict(arrowstyle='->', color=color, lw=0.8)
        )

    ax.set_xlabel("Number of unique tokens (sorted by frequency)")
    ax.set_ylabel("Cumulative corpus coverage (%)")
    ax.set_title("How many tokens are actually needed?")
    ax.set_ylim(0, 102)

    _save(fig, f"01_token_distribution_{tokenizer_name}")


def plot_loss_curves(steps, train_losses, val_losses, tokenizer_name, overfit_gap_threshold):
    """
    Two panels:
      Left  — train loss vs val loss over training steps
      Right — overfitting gap (val - train) with threshold line

    Diverging train/val loss is the classic sign of overfitting.
    The gap panel makes it easy to see when the model starts memorising.
    """
    print("Plotting loss curves...")

    gaps = [v - t for t, v in zip(train_losses, val_losses)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Training curves — {tokenizer_name} tokenizer",
        fontsize=12, fontweight='bold'
    )

    # --- Left: loss curves ---
    ax = axes[0]
    ax.plot(steps, train_losses, label="Train loss", color='steelblue',
            marker='o', markersize=5, linewidth=1.5)
    ax.plot(steps, val_losses, label="Val loss", color='tomato',
            marker='o', markersize=5, linewidth=1.5)

    best_step = steps[int(np.argmin(val_losses))]
    best_val  = min(val_losses)
    ax.axvline(best_step, color='gray', linestyle=':', linewidth=1)
    ax.annotate(f"Best val: {best_val:.4f}\n@ step {best_step}",
                xy=(best_step, best_val),
                xytext=(best_step + (steps[-1] - steps[0]) * 0.05, best_val + (max(val_losses) - best_val) * 0.15),
                fontsize=8, color='tomato',
                arrowprops=dict(arrowstyle='->', color='tomato', lw=0.8))

    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Train vs Validation Loss\n(gap between lines = overfitting)")
    ax.legend()
    ax.grid(True, alpha=0.25)

    # --- Right: overfitting gap ---
    ax = axes[1]
    ax.plot(steps, gaps, color='darkorange', marker='o', markersize=5, linewidth=1.5, label="gap = val − train")
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.axhline(overfit_gap_threshold, color='red', linestyle='--', linewidth=1.2, label=f"threshold ({overfit_gap_threshold})")
    ax.fill_between(steps, gaps, 0, alpha=0.15, color='darkorange')

    ax.set_xlabel("Training step")
    ax.set_ylabel("Val loss − Train loss")
    ax.set_title("Overfitting Gap Over Time\n(rising gap = model memorising training data)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    ax.annotate(
        "A gap growing past the red line\ntriggered early stopping.",
        xy=(0.97, 0.05), xycoords='axes fraction', ha='right', va='bottom',
        fontsize=8, color='dimgray',
        bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.7)
    )

    _save(fig, f"02_loss_curves_{tokenizer_name}")
