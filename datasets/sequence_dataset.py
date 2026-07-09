"""
SequenceDataset — sliding-window sequence dataset for CNN+LSTM baseline.

This is a thin compatibility wrapper over ISTVTDataset.  Using the same
underlying class guarantees identical train/val/test splits so the CNN+LSTM
baseline is evaluated on exactly the same data as the ISTVT model.

DataLoader factory
------------------
    from datasets.sequence_dataset import get_sequence_dataloaders
    train_loader, val_loader, test_loader = get_sequence_dataloaders()

    for frames, label in train_loader:
        # frames : (B, T, 3, H, W)  — float32, ImageNet-normalised,  T=6
        # label  : (B,)             — int64, 0=real / 1=fake
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import BATCH_SIZE, IMAGE_SIZE, NUM_WORKERS, PIN_MEMORY, SEQUENCE_LENGTH
from dataloaders import _eval_transform, _train_transform
from istvt_dataset import ISTVTDataset

# Alias — SequenceDataset IS ISTVTDataset; the alias clarifies intent at call sites
SequenceDataset = ISTVTDataset


def get_sequence_dataloaders(
    batch_size:      int             = BATCH_SIZE,
    num_workers:     int             = NUM_WORKERS,
    pin_memory:      bool            = PIN_MEMORY,
    sequence_length: int             = SEQUENCE_LENGTH,
    image_size:      Tuple[int, int] = IMAGE_SIZE,
    augment_train:   bool            = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, and test DataLoaders for sequence-based baselines (CNN+LSTM).

    Returns
    -------
    (train_loader, val_loader, test_loader)
    Each yields batches of (frames_tensor, label) where frames is (B, T, 3, H, W).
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
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )
    return train_loader, val_loader, test_loader
