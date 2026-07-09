"""
Unified baseline training pipeline for deepfake detection.

Usage
-----
    # Train Xception (frame-based)
    python -m training.train_baseline --model xception --epochs 10 --batch_size 16

    # Train ResNet-18 (frame-based)
    python -m training.train_baseline --model resnet18 --epochs 10 --batch_size 32

    # Train CNN+LSTM (video-based)
    python -m training.train_baseline --model cnn_lstm --epochs 10 --batch_size 8

    # Resume from checkpoint
    python -m training.train_baseline --model resnet18 --resume checkpoints/resnet18_last.pth

Checkpoints saved
-----------------
    checkpoints/{model}_best.pth   — best validation accuracy so far
    checkpoints/{model}_last.pth   — end of every epoch (for safe resuming)

Metrics logged per epoch
------------------------
    train_loss, train_acc, val_loss, val_acc, val_f1, val_auroc
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow imports from project root regardless of invocation directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.frame_dataset import get_frame_dataloaders
from datasets.sequence_dataset import get_sequence_dataloaders
from models.baselines.cnn_lstm import CNNLSTMBaseline
from models.baselines.resnet18_baseline import ResNet18Baseline
from models.baselines.xception_baseline import XceptionBaseline
from utils.checkpoint import resume_training, save_checkpoint
from utils.logger import get_logger
from utils.metrics import compute_metrics
from utils.seed import set_seed

# ── Constants ─────────────────────────────────────────────────────────────────

CHECKPOINT_DIR  = Path("checkpoints")
LOG_DIR         = Path("logs")
FRAME_MODELS    = {"xception", "resnet18"}
SEQUENCE_MODELS = {"cnn_lstm"}


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a baseline deepfake detection model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model", type=str, required=True,
        choices=["xception", "resnet18", "cnn_lstm"],
        help="Which baseline to train",
    )
    p.add_argument("--epochs",       type=int,   default=10,    help="Total training epochs")
    p.add_argument("--batch_size",   type=int,   default=16,    help="Samples per batch")
    p.add_argument("--lr",           type=float, default=1e-4,  help="Initial learning rate")
    p.add_argument("--weight_decay", type=float, default=1e-4,  help="AdamW weight decay")
    p.add_argument("--warmup_epochs",type=int,   default=3,     help="Linear LR warm-up epochs")
    p.add_argument("--num_workers",  type=int,   default=0,     help="DataLoader workers (0 on Windows)")
    p.add_argument("--seed",         type=int,   default=42,    help="Global random seed")
    p.add_argument("--no_pretrain",  action="store_true",       help="Train from scratch (no ImageNet weights)")
    p.add_argument("--resume",       type=str,   default=None,  help="Checkpoint path to resume from")
    return p.parse_args()


# ── Model / DataLoader factories ──────────────────────────────────────────────

def _build_model(model_name: str, pretrained: bool) -> nn.Module:
    if model_name == "xception":
        return XceptionBaseline(pretrained=pretrained)
    if model_name == "resnet18":
        return ResNet18Baseline(pretrained=pretrained)
    if model_name == "cnn_lstm":
        return CNNLSTMBaseline(pretrained=pretrained)
    raise ValueError(f"Unknown model: {model_name!r}")


def _build_dataloaders(
    model_name: str,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if model_name in FRAME_MODELS:
        return get_frame_dataloaders(batch_size=batch_size, num_workers=num_workers)
    return get_sequence_dataloaders(batch_size=batch_size, num_workers=num_workers)


# ── LR schedule: linear warm-up + cosine annealing ───────────────────────────

def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(warmup_epochs, 1))
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── Train / validate ──────────────────────────────────────────────────────────

def _train_one_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler:    torch.amp.GradScaler,
    device:    torch.device,
    epoch:     int,
    use_amp:   bool,
) -> Tuple[float, float]:
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False, dynamic_ncols=True)
    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        # BCEWithLogitsLoss expects float targets shaped (B, 1)
        targets = labels.float().unsqueeze(1).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(inputs)              # (B, 1)
            loss   = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            preds    = (torch.sigmoid(logits) >= 0.5).long()
            correct += (preds == targets.long()).sum().item()
            total   += targets.size(0)
            total_loss += loss.item()

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / total:.4f}")

    return total_loss / len(loader), correct / total


@torch.no_grad()
def _validate(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
    use_amp:   bool,
) -> Tuple[float, Dict[str, float]]:
    """Run validation. Returns (avg_loss, metrics_dict)."""
    model.eval()
    total_loss = 0.0
    y_true: List[int]   = []
    y_pred: List[int]   = []
    y_prob: List[float] = []

    pbar = tqdm(loader, desc="Validation        ", leave=False, dynamic_ncols=True)
    for inputs, labels in pbar:
        inputs  = inputs.to(device, non_blocking=True)
        targets = labels.float().unsqueeze(1).to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(inputs)
            loss   = criterion(logits, targets)

        total_loss += loss.item()

        probs = torch.sigmoid(logits).squeeze(1).cpu().tolist()
        preds = [1 if p >= 0.5 else 0 for p in probs]
        y_true.extend(labels.tolist())
        y_pred.extend(preds)
        y_prob.extend(probs)

    avg_loss = total_loss / len(loader)
    metrics  = compute_metrics(y_true, y_pred, y_prob)
    return avg_loss, metrics


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    set_seed(args.seed)

    logger = get_logger(name=f"baseline_{args.model}", log_dir=str(LOG_DIR))
    logger.info("=" * 60)
    logger.info("Baseline Training  :  %s", args.model.upper())
    logger.info("=" * 60)
    logger.info("Config: %s", vars(args))

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    logger.info("Device: %s | Mixed Precision: %s", device, use_amp)

    # ── Model ──────────────────────────────────────────────────────────────
    model    = _build_model(args.model, pretrained=not args.no_pretrain).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model: %s | Trainable parameters: %s", args.model, f"{n_params:,}")

    # ── Data ───────────────────────────────────────────────────────────────
    train_loader, val_loader, _ = _build_dataloaders(
        args.model, args.batch_size, args.num_workers
    )
    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    # ── Optimiser / loss / AMP ─────────────────────────────────────────────
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = _build_scheduler(optimizer, args.warmup_epochs, args.epochs)
    scaler    = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── Optional checkpoint resume ─────────────────────────────────────────
    start_epoch  = 0
    best_val_acc = 0.0
    history: Dict[str, List[float]] = {
        "train_losses": [], "val_losses": [], "train_accs": [], "val_accs": [],
    }
    if args.resume:
        start_epoch, best_val_acc, history = resume_training(
            args.resume, model, optimizer, scheduler, scaler, str(device)
        )
        logger.info("Resumed from %s (next epoch: %d)", args.resume, start_epoch)

    ckpt_best = CHECKPOINT_DIR / f"{args.model}_best.pth"
    ckpt_last = CHECKPOINT_DIR / f"{args.model}_last.pth"

    # ── Training loop ──────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        train_loss, train_acc = _train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, epoch, use_amp,
        )
        val_loss, val_metrics = _validate(
            model, val_loader, criterion, device, use_amp,
        )
        scheduler.step()

        val_acc = val_metrics["accuracy"]
        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        history["train_accs"].append(train_acc)
        history["val_accs"].append(val_acc)

        logger.info(
            "Epoch %03d/%03d  |  train_loss=%.4f  train_acc=%.4f  |  "
            "val_loss=%.4f  val_acc=%.4f  val_f1=%.4f  val_auroc=%.4f",
            epoch, args.epochs - 1,
            train_loss, train_acc,
            val_loss, val_acc, val_metrics["f1"], val_metrics["auroc"],
        )

        state = {
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict":    scaler.state_dict(),
            "best_val_acc":         best_val_acc,
            "train_losses":         history["train_losses"],
            "val_losses":           history["val_losses"],
            "train_accs":           history["train_accs"],
            "val_accs":             history["val_accs"],
        }

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc        = val_acc
            state["best_val_acc"] = best_val_acc
            save_checkpoint(state, ckpt_best)
            logger.info("  >> New best val_acc=%.4f  saved to %s", best_val_acc, ckpt_best)

        # Always overwrite last checkpoint (safe resumption)
        save_checkpoint(state, ckpt_last)

    logger.info("Training complete. Best val_acc=%.4f", best_val_acc)


if __name__ == "__main__":
    main()
