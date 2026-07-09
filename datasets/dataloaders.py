"""
DataLoader factory for the ISTVT dataset.

Usage
-----
    from datasets.dataloaders import get_dataloaders

    train_loader, val_loader, test_loader = get_dataloaders()

    for frames, labels in train_loader:
        # frames : (B, T, C, H, W)   — float32, normalised
        # labels : (B,)               — int64, 0=real / 1=fake
        ...

Augmentation
------------
Training uses a random horizontal flip in addition to the base transform.
Validation and test use the base transform only (no randomness), ensuring
deterministic evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

from torch.utils.data import DataLoader
from torchvision import transforms

# Ensure sibling modules are importable from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NUM_WORKERS,
    PIN_MEMORY,
    SEQUENCE_LENGTH,
)
from istvt_dataset import ISTVTDataset


# ── Per-split transforms ──────────────────────────────────────────────────────

def _train_transform(image_size: Tuple[int, int]) -> transforms.Compose:
    """
    Augmented transform used during training.

    Adds a 50 % random horizontal flip to the base ToTensor + Normalise
    pipeline.  The flip is applied independently to every frame in the
    sequence inside ``ISTVTDataset.__getitem__``.

    Note: temporal consistency of the flip within a sequence is not enforced
    here.  If strict temporal consistency is required, subclass ISTVTDataset
    and apply a shared random state across frames.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


def _eval_transform(image_size: Tuple[int, int]) -> transforms.Compose:
    """Deterministic transform used for validation and test."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


# ── DataLoader factory ────────────────────────────────────────────────────────

def get_dataloaders(
    batch_size: int             = BATCH_SIZE,
    num_workers: int            = NUM_WORKERS,
    pin_memory: bool            = PIN_MEMORY,
    sequence_length: int        = SEQUENCE_LENGTH,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    augment_train: bool         = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create and return train, val, and test DataLoaders.

    Parameters
    ----------
    batch_size : int
        Sequences per batch.
    num_workers : int
        Worker sub-processes for data loading.
        Use ``0`` on Windows when debugging to avoid spawn overhead.
    pin_memory : bool
        Pins CPU tensors for faster CPU→GPU transfer.
        Set to ``False`` when running on CPU only.
    sequence_length : int
        Frames per sequence (T dimension).
    image_size : tuple[int, int]
        ``(height, width)`` each frame is resized to.
    augment_train : bool
        If ``True``, applies random horizontal flip to training frames.

    Returns
    -------
    (train_loader, val_loader, test_loader) : tuple[DataLoader, DataLoader, DataLoader]

    Examples
    --------
    >>> train_loader, val_loader, test_loader = get_dataloaders(batch_size=8)
    >>> frames, labels = next(iter(train_loader))
    >>> frames.shape
    torch.Size([8, 6, 3, 300, 300])
    """
    train_ds = ISTVTDataset(
        split           = "train",
        sequence_length = sequence_length,
        image_size      = image_size,
        transform       = _train_transform(image_size) if augment_train else _eval_transform(image_size),
    )
    val_ds = ISTVTDataset(
        split           = "val",
        sequence_length = sequence_length,
        image_size      = image_size,
        transform       = _eval_transform(image_size),
    )
    test_ds = ISTVTDataset(
        split           = "test",
        sequence_length = sequence_length,
        image_size      = image_size,
        transform       = _eval_transform(image_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size         = batch_size,
        shuffle            = True,
        num_workers        = num_workers,
        pin_memory         = pin_memory,
        drop_last          = True,
        persistent_workers = num_workers > 0,
        prefetch_factor    = 2 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size         = batch_size,
        shuffle            = False,
        num_workers        = num_workers,
        pin_memory         = pin_memory,
        drop_last          = False,
        persistent_workers = num_workers > 0,
        prefetch_factor    = 2 if num_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size         = batch_size,
        shuffle            = False,
        num_workers        = num_workers,
        pin_memory         = pin_memory,
        drop_last          = False,
        persistent_workers = num_workers > 0,
        prefetch_factor    = 2 if num_workers > 0 else None,
    )

    return train_loader, val_loader, test_loader