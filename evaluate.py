"""
evaluate.py
===========
Comprehensive evaluation of the trained GPT-style Transformer.

Metrics computed on the TEST split:
  ① Cross-entropy loss
  ② Perplexity               = exp(loss)
  ③ Top-1 accuracy           = fraction of positions where argmax prediction == target
  ④ Top-5 accuracy           = fraction where target appears in the top-5 predictions
  ⑤ Random baseline          (uniform distribution over vocab) for comparison

Usage:
    python evaluate.py
    python evaluate.py --checkpoint best_model.pt --batch_size 64
"""

import argparse
import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_pipeline import build_pipeline, SEQ_LENGTH, BATCH_SIZE
from transformer_model import GPTLanguageModel


# ---------------------------------------------------------------------------
# Metric accumulators
# ---------------------------------------------------------------------------
class MetricAccumulator:
    """
    Accumulates loss, top-1 hits, top-5 hits, and total tokens
    over many batches, then computes aggregate metrics.
    """
    def __init__(self) -> None:
        self.total_loss  = 0.0
        self.top1_hits   = 0
        self.top5_hits   = 0
        self.total_count = 0
        self.n_batches   = 0

    def update(
        self,
        loss       : float,
        top1_correct: int,
        top5_correct: int,
        n_tokens   : int,
    ) -> None:
        self.total_loss  += loss
        self.top1_hits   += top1_correct
        self.top5_hits   += top5_correct
        self.total_count += n_tokens
        self.n_batches   += 1

    def compute(self) -> Dict[str, float]:
        avg_loss   = self.total_loss / max(self.n_batches, 1)
        perplexity = math.exp(min(avg_loss, 20))   # cap for display safety
        top1_acc   = self.top1_hits   / max(self.total_count, 1)
        top5_acc   = self.top5_hits   / max(self.total_count, 1)
        return {
            "loss"      : avg_loss,
            "perplexity": perplexity,
            "top1_acc"  : top1_acc,
            "top5_acc"  : top5_acc,
        }


# ---------------------------------------------------------------------------
# Per-batch helpers
# ---------------------------------------------------------------------------
def compute_batch_metrics(
    logits : torch.Tensor,   # (B, T, V)
    targets: torch.Tensor,   # (B, T)
    pad_id : int,
) -> Tuple[float, int, int, int]:
    """
    Compute loss and accuracy counts for a single batch.

    Args:
        logits  : raw model output
        targets : ground-truth token ids
        pad_id  : id to exclude from counting (PAD tokens)

    Returns:
        (loss_scalar, top1_correct, top5_correct, n_non_pad_tokens)
    """
    B, T, V = logits.shape

    # Flatten for loss computation
    flat_logits  = logits.view(B * T, V)      # (B*T, V)
    flat_targets = targets.view(B * T)         # (B*T,)

    # Standard cross-entropy (no label smoothing for evaluation – exact metric)
    loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=pad_id, reduction="mean")

    # Mask out PAD positions for accuracy
    non_pad_mask = (flat_targets != pad_id)                                # (B*T,)
    n_tokens     = non_pad_mask.sum().item()

    # Top-1 accuracy: predicted token == target
    top1_pred    = flat_logits.argmax(dim=-1)                              # (B*T,)
    top1_correct = (top1_pred[non_pad_mask] == flat_targets[non_pad_mask]).sum().item()

    # Top-5 accuracy: target is in the top-5 predicted tokens
    _, top5_pred = torch.topk(flat_logits, k=5, dim=-1)                   # (B*T, 5)
    # Expand targets for comparison
    targets_exp  = flat_targets.unsqueeze(1).expand_as(top5_pred)         # (B*T, 5)
    in_top5      = (top5_pred == targets_exp).any(dim=-1)                  # (B*T,)
    top5_correct = in_top5[non_pad_mask].sum().item()

    return loss.item(), int(top1_correct), int(top5_correct), int(n_tokens)


# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------
def random_baseline_metrics(vocab_size: int) -> Dict[str, float]:
    """
    Theoretical metrics for a model that predicts a uniform distribution
    over the entire vocabulary at every position.

    - loss        = log(vocab_size)          (entropy of uniform distribution)
    - perplexity  = vocab_size               (uniform distribution has PPL = V)
    - top-1 acc   = 1 / vocab_size
    - top-5 acc   = 5 / vocab_size
    """
    loss      = math.log(vocab_size)
    ppl       = float(vocab_size)
    top1_acc  = 1.0 / vocab_size
    top5_acc  = 5.0 / vocab_size
    return {
        "loss"      : loss,
        "perplexity": ppl,
        "top1_acc"  : top1_acc,
        "top5_acc"  : top5_acc,
    }


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_evaluation(
    checkpoint_path: str  = "best_model.pt",
    batch_size     : int  = BATCH_SIZE,
    device_str     : str  = "auto",
) -> None:
    """
    Full evaluation pipeline:
      1. Rebuild data pipeline (test split only)
      2. Load model from checkpoint
      3. Compute all metrics on the test set
      4. Print comparison table (model vs random baseline)
    """
    # ── Device ──────────────────────────────────────────────────────────────
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"[eval] Device: {device}")

    # ── Data pipeline ────────────────────────────────────────────────────────
    print("[eval] Building data pipeline …")
    _, _, test_dl, vocab = build_pipeline(
        seq_length = SEQ_LENGTH,
        batch_size = batch_size,
    )
    vocab_size = len(vocab)
    pad_id     = vocab.token2id["<PAD>"]
    print(f"[eval] Vocabulary size : {vocab_size}")
    print(f"[eval] Test batches    : {len(test_dl)}")

    # ── Load model from checkpoint ───────────────────────────────────────────
    import os
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Please run train.py first."
        )

    ckpt   = torch.load(checkpoint_path, map_location=device)
    config = ckpt["config"]

    model = GPTLanguageModel(
        vocab_size     = vocab_size,
        d_model        = config["d_model"],
        num_heads      = config["num_heads"],
        num_layers     = config["num_layers"],
        d_ff           = config["d_ff"],
        max_seq_length = config["max_seq_length"],
        dropout        = 0.0,     # no dropout during evaluation
        pad_idx        = pad_id,
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[eval] Loaded checkpoint: epoch={ckpt['epoch']}, "
          f"val_loss={ckpt['val_loss']:.4f}")

    # ── Evaluate on test set ─────────────────────────────────────────────────
    print("\n[eval] Running evaluation on test set …")
    acc = MetricAccumulator()

    for batch_idx, (x, y) in enumerate(test_dl):
        x = x.to(device, non_blocking=True)   # (B, T)
        y = y.to(device, non_blocking=True)   # (B, T)

        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(x)                  # (B, T, V)

        loss, top1, top5, n = compute_batch_metrics(logits, y, pad_id)
        acc.update(loss, top1, top5, n)

        # Progress indicator every 50 batches
        if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(test_dl):
            print(f"  batch {batch_idx+1}/{len(test_dl)} …", end="\r")

    model_metrics   = acc.compute()
    random_metrics  = random_baseline_metrics(vocab_size)

    # ── Print results table ───────────────────────────────────────────────────
    col_w = 22
    print(f"\n\n{'━'*70}")
    print(f"  {'Metric':<{col_w}} {'Trained Model':>18}  {'Random Baseline':>18}")
    print(f"{'━'*70}")

    metric_labels = {
        "loss"      : "Cross-Entropy Loss",
        "perplexity": "Perplexity",
        "top1_acc"  : "Top-1 Accuracy",
        "top5_acc"  : "Top-5 Accuracy",
    }

    for key, label in metric_labels.items():
        m_val = model_metrics[key]
        r_val = random_metrics[key]

        # Format: loss/ppl as float, accuracies as percentage
        if key in ("top1_acc", "top5_acc"):
            m_str = f"{m_val * 100:.2f}%"
            r_str = f"{r_val * 100:.2f}%"
            # Relative improvement
            imp   = ((m_val - r_val) / r_val) * 100
            symbol = "↑" if imp > 0 else "↓"
            imp_str = f"  {symbol}{abs(imp):.1f}% vs baseline"
        else:
            m_str = f"{m_val:.4f}"
            r_str = f"{r_val:.4f}"
            # For loss/ppl, lower is better
            imp   = ((r_val - m_val) / r_val) * 100
            symbol = "↑" if imp > 0 else "↓"
            imp_str = f"  {symbol}{abs(imp):.1f}% better than baseline"

        print(f"  {label:<{col_w}} {m_str:>18}  {r_str:>18}  {imp_str}")

    print(f"{'━'*70}")
    print(f"\n  Model parameters     : {model.count_parameters():,}")
    print(f"  Checkpoint epoch     : {ckpt['epoch']}")
    print(f"  Best validation loss : {ckpt['val_loss']:.4f}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GPT language model on test set")
    parser.add_argument("--checkpoint",  type=str, default="best_model.pt")
    parser.add_argument("--batch_size",  type=int, default=BATCH_SIZE)
    parser.add_argument("--device",      type=str, default="auto",
                        choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        checkpoint_path = args.checkpoint,
        batch_size      = args.batch_size,
        device_str      = args.device,
    )
