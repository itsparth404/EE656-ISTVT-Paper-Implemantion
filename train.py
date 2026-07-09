"""
train.py — Full training + validation pipeline for ISTVT deepfake detection.

Usage
-----
    python train.py                          # train from scratch
    python train.py --resume checkpoints/last_model.pth

Checkpoints saved
-----------------
    checkpoints/best_model.pth   — best validation accuracy
    checkpoints/last_model.pth   — end of every epoch (for resuming)

Plots saved
-----------
    training_loss.png  /  validation_loss.png
    training_accuracy.png  /  validation_accuracy.png
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import json

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on headless servers
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from safetensors.torch import save_file as save_safetensors
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from datasets.dataloaders import get_dataloaders
from models.istvt import ISTVT
from utils.checkpoint import resume_training, save_checkpoint
from utils.logger import get_logger
from utils.metrics import compute_metrics
from utils.seed import set_seed


# ── LR schedule: linear warmup + cosine annealing ────────────────────────────

def _build_scheduler(
    optimizer:     torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs:  int,
) -> LambdaLR:
    """Linear warmup for the first `warmup_epochs`, then cosine decay."""
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            # Scale from 0 → 1 linearly
            return float(epoch + 1) / float(max(1, warmup_epochs))
        # Cosine decay from 1 → 0
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda=lr_lambda)


# ── Training epoch ────────────────────────────────────────────────────────────

def train_one_epoch(
    model:     nn.Module,
    loader:    torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler:    torch.cuda.amp.GradScaler,
    device:    str,
    epoch:     int,
    use_amp:   bool,
) -> Tuple[float, float]:
    """
    Run one training epoch.

    Returns
    -------
    (avg_loss, accuracy)
    """
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False, dynamic_ncols=True)
    for frames, labels in pbar:
        frames = frames.to(device, non_blocking=True)
        # BCEWithLogitsLoss needs float labels shaped (B, 1) to match logit
        targets = labels.float().unsqueeze(1).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type='cuda', enabled=use_amp):
            logit = model(frames)              # (B, 1)
            loss  = criterion(logit, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            preds    = (torch.sigmoid(logit) >= 0.5).long()
            correct += (preds == targets.long()).sum().item()
            total   += targets.size(0)
            total_loss += loss.item()

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / max(total, 1):.4f}")

    return total_loss / len(loader), correct / max(total, 1)


# ── Validation epoch ──────────────────────────────────────────────────────────

def validate(
    model:     nn.Module,
    loader:    torch.utils.data.DataLoader,
    criterion: nn.Module,
    device:    str,
    use_amp:   bool,
) -> Tuple[float, Dict[str, float]]:
    """
    Run one validation epoch.

    Returns
    -------
    (avg_loss, metrics_dict)
    """
    model.eval()
    total_loss  = 0.0
    all_labels: List[int]   = []
    all_preds:  List[int]   = []
    all_probs:  List[float] = []

    with torch.no_grad():
        pbar = tqdm(loader, desc="Validation", leave=False, dynamic_ncols=True)
        for frames, labels in pbar:
            frames  = frames.to(device, non_blocking=True)
            targets = labels.float().unsqueeze(1).to(device, non_blocking=True)

            with torch.amp.autocast(device_type='cuda', enabled=use_amp):
                logit = model(frames)
                loss  = criterion(logit, targets)

            probs = torch.sigmoid(logit).squeeze(1).cpu()
            preds = (probs >= 0.5).long()

            all_labels.extend(labels.tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())
            total_loss += loss.item()

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    return total_loss / len(loader), metrics


# ── Plotting ──────────────────────────────────────────────────────────────────

def _save_plot(
    values:   List[float],
    title:    str,
    ylabel:   str,
    filename: str,
) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(values) + 1), values, linewidth=1.5)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ISTVT on FaceForensics++")
    parser.add_argument("--resume",     type=str,   default=None,
                        help="Path to a checkpoint to resume from.")
    parser.add_argument("--epochs",     type=int,   default=config.NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int,   default=config.BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=config.LEARNING_RATE)
    parser.add_argument("--depth",      type=int,   default=config.DEPTH,
                        help="Number of ISTVT transformer blocks.")
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────────────────
    set_seed(config.SEED)
    logger  = get_logger("istvt_train", log_dir=str(config.LOG_DIR))
    device  = config.DEVICE
    use_amp = torch.cuda.is_available()

    logger.info("=" * 60)
    logger.info("ISTVT Training")
    logger.info("=" * 60)
    logger.info(f"Device    : {device}  (AMP={use_amp})")
    logger.info(f"Epochs    : {args.epochs}  |  Batch: {args.batch_size}  |  LR: {args.lr}")

    # ── Data ───────────────────────────────────────────────────────────
    train_loader, val_loader, _ = get_dataloaders(
        batch_size  = args.batch_size,
        num_workers = config.NUM_WORKERS,
    )
    logger.info(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # ── Model ──────────────────────────────────────────────────────────
    model = ISTVT(
        depth     = args.depth,
        embed_dim = config.EMBED_DIM,
        num_heads = config.NUM_HEADS,
        mlp_ratio = config.MLP_RATIO,
        dropout   = config.DROPOUT,
    ).to(device)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters — Total: {total:,}  Trainable: {trainable:,}")

    # ── Optimization ───────────────────────────────────────────────────
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr           = args.lr,
        momentum     = config.MOMENTUM,
        weight_decay = config.WEIGHT_DECAY,
    )
    scheduler = _build_scheduler(optimizer, config.WARMUP_EPOCHS, args.epochs)
    scaler    = torch.amp.GradScaler('cuda', enabled=use_amp)

    # ── Training history ───────────────────────────────────────────────
    start_epoch  = 1
    best_val_acc = 0.0
    history: Dict[str, List[float]] = {
        "train_losses": [], "val_losses": [],
        "train_accs":   [], "val_accs":   [],
    }

    # ── Resume ─────────────────────────────────────────────────────────
    if args.resume:
        start_epoch, best_val_acc, history = resume_training(
            args.resume, model, optimizer, scheduler, scaler, device,
        )
        logger.info(f"Resumed from {args.resume}  (starting epoch {start_epoch})")

    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Epoch loop ─────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, epoch, use_amp,
        )
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, use_amp,
        )
        scheduler.step()

        val_acc = val_metrics["accuracy"]
        lr_now  = optimizer.param_groups[0]["lr"]

        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        history["train_accs"].append(train_acc)
        history["val_accs"].append(val_acc)

        logger.info(
            f"Epoch {epoch:03d}/{args.epochs}  "
            f"| Train Loss {train_loss:.4f}  Acc {train_acc:.4f}  "
            f"| Val Loss {val_loss:.4f}  Acc {val_acc:.4f}  "
            f"P {val_metrics['precision']:.4f}  R {val_metrics['recall']:.4f}  "
            f"F1 {val_metrics['f1']:.4f}  "
            f"| LR {lr_now:.2e}"
        )

        # Build state dict for checkpointing
        state = {
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict":    scaler.state_dict(),
            "best_val_acc":         best_val_acc,
            **history,
        }

        # Always save last checkpoint (enables resuming)
        save_checkpoint(state, config.CHECKPOINT_DIR / config.LAST_CKPT)

        # Save best checkpoint when validation accuracy improves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            state["best_val_acc"] = best_val_acc
            save_checkpoint(state, config.CHECKPOINT_DIR / config.BEST_CKPT)
            logger.info(f"  ** New best val_acc {best_val_acc:.4f} — saved best_model.pth")

    # ── Dump model for Hugging Face / future use ───────────────────────────────
    best_ckpt_path = config.CHECKPOINT_DIR / config.BEST_CKPT
    if best_ckpt_path.exists():
        best_state = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(best_state["model_state_dict"])
        logger.info(f"Loaded best weights from {best_ckpt_path} for export")

    dump_dir = config.CHECKPOINT_DIR / "model_dump"
    dump_dir.mkdir(parents=True, exist_ok=True)

    # weights in safetensors format (HF standard — safe, fast, no arbitrary code)
    save_safetensors(model.state_dict(), dump_dir / "model.safetensors")

    # architecture config as JSON so anyone can reconstruct the model
    model_config = {
        "architecture": "ISTVT",
        "depth":        args.depth,
        "embed_dim":    config.EMBED_DIM,
        "num_heads":    config.NUM_HEADS,
        "mlp_ratio":    config.MLP_RATIO,
        "dropout":      config.DROPOUT,
        "num_classes":  1,
        "best_val_acc": round(best_val_acc, 6),
    }
    with open(dump_dir / "config.json", "w") as f:
        json.dump(model_config, f, indent=2)

    logger.info(f"Model dump saved → {dump_dir}/")
    logger.info("  model.safetensors  — weights (upload directly to HF Hub)")
    logger.info("  config.json        — architecture config")
    logger.info(
        "To reload locally:\n"
        "  from safetensors.torch import load_file\n"
        "  ckpt = load_file('model_dump/model.safetensors')\n"
        "  model = ISTVT(**{k: v for k, v in cfg.items() if k in ISTVT.__init__.__code__.co_varnames})\n"
        "  model.load_state_dict(ckpt)"
    )

    # ── Save training curves ────────────────────────────────────────────
    _save_plot(history["train_losses"], "Training Loss",     "Loss",     "training_loss.png")
    _save_plot(history["val_losses"],   "Validation Loss",   "Loss",     "validation_loss.png")
    _save_plot(history["train_accs"],   "Training Accuracy", "Accuracy", "training_accuracy.png")
    _save_plot(history["val_accs"],     "Validation Accuracy","Accuracy","validation_accuracy.png")
    logger.info("Plots saved: training_loss.png, validation_loss.png, "
                "training_accuracy.png, validation_accuracy.png")
    logger.info(f"Training complete.  Best Val Acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
