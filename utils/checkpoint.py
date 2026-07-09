"""
utils/checkpoint.py — Save, load, and resume training checkpoints.

Checkpoint format
-----------------
{
    "epoch"               : int,
    "model_state_dict"    : OrderedDict,
    "optimizer_state_dict": dict,
    "scheduler_state_dict": dict,
    "scaler_state_dict"   : dict,
    "best_val_acc"        : float,
    "train_losses"        : List[float],
    "val_losses"          : List[float],
    "train_accs"          : List[float],
    "val_accs"            : List[float],
}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


def save_checkpoint(state: Dict[str, Any], filepath: Path | str) -> None:
    """
    Serialize and write a training checkpoint.

    Creates parent directories if they do not exist.

    Parameters
    ----------
    state    : dict   Checkpoint payload (see module docstring).
    filepath : Path   Destination file (usually .pth).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, filepath)


def load_checkpoint(
    filepath:  Path | str,
    model:     nn.Module,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    scaler:    Optional[Any] = None,
    device:    str           = "cpu",
) -> Dict[str, Any]:
    """
    Load a checkpoint and restore model (and optionally optimizer/scheduler/scaler) weights.

    Parameters
    ----------
    filepath  : checkpoint file path.
    model     : model whose weights will be restored.
    optimizer : optional; restored if present in checkpoint.
    scheduler : optional; restored if present in checkpoint.
    scaler    : optional; restored if present in checkpoint.
    device    : map_location for torch.load.

    Returns
    -------
    The raw checkpoint dict (callers may read extra keys like 'epoch').
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    ckpt = torch.load(filepath, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return ckpt


def resume_training(
    checkpoint_path: Path | str,
    model:     nn.Module,
    optimizer: Any,
    scheduler: Any,
    scaler:    Any,
    device:    str = "cpu",
) -> Tuple[int, float, Dict[str, list]]:
    """
    Restore full training state from a checkpoint.

    Parameters
    ----------
    checkpoint_path : path to the checkpoint file.
    model, optimizer, scheduler, scaler : objects to restore in-place.
    device : map location.

    Returns
    -------
    start_epoch  : int    Next epoch to run (last saved epoch + 1).
    best_val_acc : float  Best validation accuracy seen so far.
    history      : dict   {'train_losses', 'val_losses', 'train_accs', 'val_accs'}
    """
    ckpt = load_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler, device)

    start_epoch  = ckpt.get("epoch", 0) + 1
    best_val_acc = ckpt.get("best_val_acc", 0.0)
    history = {
        "train_losses": ckpt.get("train_losses", []),
        "val_losses":   ckpt.get("val_losses",   []),
        "train_accs":   ckpt.get("train_accs",   []),
        "val_accs":     ckpt.get("val_accs",      []),
    }
    return start_epoch, best_val_acc, history
