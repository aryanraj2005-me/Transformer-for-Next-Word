"""
train.py
========
Training script for the GPT-style Transformer language model.

Features:
  - CrossEntropy loss with label smoothing
  - Adam optimiser
  - Linear warmup + cosine decay learning-rate schedule
  - Gradient clipping
  - Per-epoch validation with perplexity reporting
  - Early stopping (patience-based)
  - Best-model checkpoint saving
  - Resumable training (loads checkpoint if present)
"""

import argparse
import math
import os
import time
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_pipeline import build_pipeline, SEQ_LENGTH, BATCH_SIZE
from transformer_model import GPTLanguageModel

# ---------------------------------------------------------------------------
# Hyper-parameters  (can also be overridden via CLI – see argparse below)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # model
    "d_model"        : 128,
    "num_heads"      : 4,
    "num_layers"     : 2,
    "d_ff"           : 512,
    "max_seq_length" : SEQ_LENGTH,
    "dropout"        : 0.1,
    # training
    "epochs"         : 30,
    "batch_size"     : BATCH_SIZE,
    "lr"             : 3e-4,
    "label_smoothing": 0.1,
    "grad_clip"      : 1.0,
    "warmup_steps"   : 500,
    "patience"       : 5,          # early-stopping patience (epochs)
    "checkpoint_path": "best_model.pt",
}


# ---------------------------------------------------------------------------
# 1. Learning-rate schedule: linear warmup + cosine decay
# ---------------------------------------------------------------------------
def get_lr(
    step        : int,
    d_model     : int,
    warmup_steps: int,
    total_steps : int,
    base_lr     : float,
) -> float:
    """
    Combines two regimes:
      Phase 1 (0 → warmup_steps)  : linear ramp from 0 to base_lr
      Phase 2 (warmup_steps → end) : cosine decay from base_lr → base_lr * 0.1

    Args:
        step         : current optimiser step (0-indexed)
        d_model      : model embedding dimension (used only for logging here)
        warmup_steps : number of warm-up steps
        total_steps  : total number of training steps
        base_lr      : peak learning rate

    Returns:
        lr : scheduled learning rate for the current step
    """
    if step < warmup_steps:
        # Linear warm-up
        return base_lr * (step + 1) / warmup_steps
    else:
        # Cosine annealing
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_lr = base_lr * 0.1
        return min_lr + (base_lr - min_lr) * cosine_factor


# ---------------------------------------------------------------------------
# 2. Label-smoothed cross-entropy loss
# ---------------------------------------------------------------------------
class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.

    Instead of hard one-hot targets, the ground-truth probability is
    (1 - smoothing) + smoothing / vocab_size  and all other classes
    share the remaining smoothing mass uniformly.

    This regularises the model and prevents over-confident predictions.

    Args:
        vocab_size      : number of classes V
        smoothing       : label smoothing coefficient ε  (0 → standard CE)
        ignore_index    : token id to ignore (e.g. PAD)
    """

    def __init__(
        self,
        vocab_size  : int,
        smoothing   : float = 0.1,
        ignore_index: int   = 0,
    ) -> None:
        super().__init__()
        self.vocab_size   = vocab_size
        self.smoothing    = smoothing
        self.ignore_index = ignore_index
        self.confidence   = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  : (N, V)  raw unnormalised scores
            targets : (N,)    ground-truth token ids

        Returns:
            Scalar loss (mean over non-ignored positions).
        """
        # Log-softmax for numerical stability
        log_probs = torch.log_softmax(logits, dim=-1)  # (N, V)

        # Build smooth target distribution
        smooth_targets = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 1))
        smooth_targets.scatter_(1, targets.unsqueeze(1), self.confidence)

        # NLL loss against smooth distribution
        loss = -(smooth_targets * log_probs).sum(dim=-1)  # (N,)

        # Mask out PAD positions
        mask = (targets != self.ignore_index)
        loss = loss[mask]

        return loss.mean() if mask.any() else loss.sum()


# ---------------------------------------------------------------------------
# 3. Training loop (one epoch)
# ---------------------------------------------------------------------------
def train_one_epoch(
    model      : GPTLanguageModel,
    loader     : DataLoader,
    criterion  : nn.Module,
    optimiser  : torch.optim.Optimizer,
    scaler     : torch.cuda.amp.GradScaler,
    device     : torch.device,
    config     : dict,
    global_step: int,
    total_steps: int,
) -> Tuple[float, int]:
    """
    Run a single training epoch.

    Returns:
        avg_loss    : mean loss over all batches in this epoch
        global_step : updated global step counter
    """
    model.train()
    total_loss = 0.0

    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)   # (B, T)
        y = y.to(device, non_blocking=True)   # (B, T)

        # Update learning rate for this step
        lr = get_lr(
            step         = global_step,
            d_model      = config["d_model"],
            warmup_steps = config["warmup_steps"],
            total_steps  = total_steps,
            base_lr      = config["lr"],
        )
        for param_group in optimiser.param_groups:
            param_group["lr"] = lr

        optimiser.zero_grad()

        # Mixed-precision forward pass
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(x)                      # (B, T, V)
            # Reshape for loss: merge batch and time dimensions
            B, T, V = logits.shape
            loss = criterion(
                logits.view(B * T, V),             # (B*T, V)
                y.view(B * T),                     # (B*T,)
            )

        # Backward + gradient clipping + optimiser step
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimiser)
        scaler.update()

        total_loss  += loss.item()
        global_step += 1

    avg_loss = total_loss / len(loader)
    return avg_loss, global_step


# ---------------------------------------------------------------------------
# 4. Validation loop
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model    : GPTLanguageModel,
    loader   : DataLoader,
    criterion: nn.Module,
    device   : torch.device,
) -> Tuple[float, float]:
    """
    Evaluate model on a DataLoader.

    Returns:
        avg_loss   : mean cross-entropy loss
        perplexity : exp(avg_loss)
    """
    model.eval()
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(x)
            B, T, V = logits.shape
            loss = criterion(logits.view(B * T, V), y.view(B * T))

        total_loss += loss.item()

    avg_loss   = total_loss / len(loader)
    perplexity = math.exp(min(avg_loss, 20))   # cap to avoid overflow for display
    return avg_loss, perplexity


# ---------------------------------------------------------------------------
# 5. Checkpoint helpers
# ---------------------------------------------------------------------------
def save_checkpoint(
    model     : GPTLanguageModel,
    optimiser : torch.optim.Optimizer,
    epoch     : int,
    val_loss  : float,
    config    : dict,
    path      : str,
) -> None:
    """Save model + optimiser state and hyper-params to disk."""
    torch.save({
        "epoch"      : epoch,
        "model_state": model.state_dict(),
        "optim_state": optimiser.state_dict(),
        "val_loss"   : val_loss,
        "config"     : config,
    }, path)
    print(f"  [ckpt] Saved best model → {path}  (val_loss={val_loss:.4f})")


def load_checkpoint(
    path      : str,
    model     : GPTLanguageModel,
    optimiser : torch.optim.Optimizer,
) -> Tuple[int, float]:
    """Load checkpoint; returns (start_epoch, best_val_loss)."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    optimiser.load_state_dict(ckpt["optim_state"])
    print(f"[ckpt] Resumed from epoch {ckpt['epoch']}  val_loss={ckpt['val_loss']:.4f}")
    return ckpt["epoch"] + 1, ckpt["val_loss"]


# ---------------------------------------------------------------------------
# 6. Main training entry point
# ---------------------------------------------------------------------------
def train(config: dict) -> None:
    """Full training pipeline."""

    # ── Device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}")

    # ── Data ────────────────────────────────────────────────────────────────
    train_dl, val_dl, _, vocab = build_pipeline(
        seq_length = config["max_seq_length"],
        batch_size = config["batch_size"],
    )
    vocab_size = len(vocab)
    print(f"[train] Vocabulary size: {vocab_size}")

    # ── Model ───────────────────────────────────────────────────────────────
    model = GPTLanguageModel(
        vocab_size     = vocab_size,
        d_model        = config["d_model"],
        num_heads      = config["num_heads"],
        num_layers     = config["num_layers"],
        d_ff           = config["d_ff"],
        max_seq_length = config["max_seq_length"],
        dropout        = config["dropout"],
        pad_idx        = vocab.token2id["<PAD>"],
    ).to(device)

    print(f"[train] Parameters: {model.count_parameters():,}")

    # ── Loss & Optimiser ────────────────────────────────────────────────────
    criterion = LabelSmoothingCrossEntropy(
        vocab_size   = vocab_size,
        smoothing    = config["label_smoothing"],
        ignore_index = vocab.token2id["<PAD>"],
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4)

    # Mixed-precision scaler (no-op on CPU)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    # ── Optional: resume from checkpoint ────────────────────────────────────
    start_epoch    = 0
    best_val_loss  = float("inf")
    patience_count = 0

    if os.path.exists(config["checkpoint_path"]):
        start_epoch, best_val_loss = load_checkpoint(
            config["checkpoint_path"], model, optimiser
        )

    # ── LR-schedule total steps ─────────────────────────────────────────────
    total_steps  = config["epochs"] * len(train_dl)
    global_step  = start_epoch * len(train_dl)

    # ── Training loop ────────────────────────────────────────────────────────
    print(f"\n[train] Starting training for {config['epochs']} epochs …\n")
    for epoch in range(start_epoch, config["epochs"]):
        t0 = time.time()

        train_loss, global_step = train_one_epoch(
            model, train_dl, criterion, optimiser, scaler,
            device, config, global_step, total_steps
        )
        val_loss, val_ppl = evaluate(model, val_dl, criterion, device)
        elapsed = time.time() - t0

        current_lr = optimiser.param_groups[0]["lr"]
        print(
            f"Epoch {epoch+1:03d}/{config['epochs']} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_ppl={val_ppl:.2f} | "
            f"lr={current_lr:.2e} | "
            f"time={elapsed:.1f}s"
        )

        # ── Checkpoint best model ──────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            save_checkpoint(model, optimiser, epoch, val_loss, config,
                            config["checkpoint_path"])
        else:
            patience_count += 1
            print(f"  [early_stop] No improvement for {patience_count}/{config['patience']} epochs")

        # ── Early stopping ─────────────────────────────────────────────────
        if patience_count >= config["patience"]:
            print(f"\n[train] Early stopping triggered after epoch {epoch+1}.")
            break

    print(f"\n[train] Training complete. Best val loss = {best_val_loss:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GPT-style language model")
    for k, v in DEFAULT_CONFIG.items():
        parser.add_argument(f"--{k}", type=type(v), default=v)
    return parser.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    config = vars(args)
    train(config)
