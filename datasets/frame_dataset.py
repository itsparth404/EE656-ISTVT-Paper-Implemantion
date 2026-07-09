"""
FrameDataset — single-frame dataset for frame-based baselines (Xception, ResNet-18).

Sampling strategy
-----------------
Training  : one random frame drawn per __getitem__ call (provides variety across epochs).
Val / Test: the middle frame of each video (deterministic, reproducible evaluation).

The same video-level train/val/test splits from ISTVTDataset are reused via
get_splits(), preventing data leakage and ensuring a fair comparison.

DataLoader factory
------------------
    from datasets.frame_dataset import get_frame_dataloaders
    train_loader, val_loader, test_loader = get_frame_dataloaders()

    for frame, label in train_loader:
        # frame : (B, 3, H, W)  — float32, ImageNet-normalised
        # label : (B,)          — int64, 0=real / 1=fake
"""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    BATCH_SIZE,
    CATEGORY_LABELS,
    CROPPED_FACES_ROOT,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NUM_WORKERS,
    PIN_MEMORY,
    RANDOM_SEED,
    SPLIT_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
)
from split_utils import get_splits

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


class FrameDataset(Dataset):
    """
    Single-frame dataset for frame-based deepfake detection baselines.

    Each sample corresponds to one video; __getitem__ returns a single frame
    (random during training, middle frame during eval) and the video label.

    Parameters
    ----------
    split : str
        One of "train", "val", "test".
    cropped_faces_root : Path
        Root of the cropped_faces/ directory.
    image_size : tuple[int, int]
        Target (H, W) applied by transforms.Resize.
    transform : callable, optional
        Transform applied to each PIL Image. Defaults to ToTensor + ImageNet norm.
    category_labels : dict[str, int], optional
        Mapping from category folder names to integer labels.
    split_dir : Path, optional
        Directory containing split CSVs shared with ISTVTDataset.
    random_frame : bool
        If True  (training)  : sample a uniformly-random frame each call.
        If False (val / test): always return the middle frame.
    """

    def __init__(
        self,
        split: str,
        cropped_faces_root: Path                  = CROPPED_FACES_ROOT,
        image_size: Tuple[int, int]               = IMAGE_SIZE,
        transform: Optional[Callable]             = None,
        category_labels: Optional[Dict[str, int]] = None,
        split_dir: Path                           = SPLIT_DIR,
        random_frame: bool                        = True,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test'; got '{split}'")

        self.split              = split
        self.cropped_faces_root = Path(cropped_faces_root)
        self.image_size         = image_size
        self.transform          = transform or _eval_transform(image_size)
        self.category_labels    = category_labels or dict(CATEGORY_LABELS)
        self.random_frame       = random_frame

        all_splits = get_splits(
            cropped_faces_root = self.cropped_faces_root,
            categories         = list(self.category_labels),
            split_dir          = Path(split_dir),
            train_ratio        = TRAIN_RATIO,
            val_ratio          = VAL_RATIO,
            seed               = RANDOM_SEED,
        )
        video_pairs = all_splits[split]

        # Build index: list of (sorted_frame_paths, label) per video
        self._videos: List[Tuple[List[Path], int]] = []
        n_skipped = 0
        for category, video_name in video_pairs:
            video_dir = self.cropped_faces_root / category / video_name
            if not video_dir.exists():
                logger.warning("Missing video dir, skipping: %s", video_dir)
                n_skipped += 1
                continue
            frames = sorted(
                p for p in video_dir.iterdir()
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            )
            if not frames:
                logger.debug("Empty video dir, skipping: %s", video_dir)
                n_skipped += 1
                continue
            label = self.category_labels[category]
            self._videos.append((frames, label))

        if n_skipped:
            logger.warning("FrameDataset [%s]: %d video(s) skipped", split, n_skipped)

        logger.info("FrameDataset [%s]: %d videos", split, len(self._videos))

    # ── Dataset interface ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._videos)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Returns
        -------
        frame : torch.Tensor  Shape (3, H, W)  float32, normalised
        label : int           0=real, 1=fake
        """
        frames, label = self._videos[idx]
        if self.random_frame:
            path = random.choice(frames)
        else:
            path = frames[len(frames) // 2]     # deterministic middle frame

        img = Image.open(path).convert("RGB")
        return self.transform(img), label

    # ── Inspection helpers ─────────────────────────────────────────────────────

    def class_distribution(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for _, label in self._videos:
            counts[label] = counts.get(label, 0) + 1
        return counts

    def print_stats(self) -> None:
        dist  = self.class_distribution()
        total = len(self._videos)
        real  = dist.get(0, 0)
        fake  = dist.get(1, 0)
        print(f"\n{'-' * 52}")
        print(f"  FrameDataset      : {self.split}")
        print(f"  Videos (total)    : {total:>6,}")
        print(f"    Real  (label=0) : {real:>6,}  ({100*real/max(total,1):.1f}%)")
        print(f"    Fake  (label=1) : {fake:>6,}  ({100*fake/max(total,1):.1f}%)")
        print(f"{'-' * 52}")


# ── Transforms ────────────────────────────────────────────────────────────────

def _train_transform(image_size: Tuple[int, int]) -> transforms.Compose:
    """Augmented transform for training: flip + colour jitter."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


def _eval_transform(image_size: Tuple[int, int]) -> transforms.Compose:
    """Deterministic transform for validation and test."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


# ── DataLoader factory ────────────────────────────────────────────────────────

def get_frame_dataloaders(
    batch_size:    int             = BATCH_SIZE,
    num_workers:   int             = NUM_WORKERS,
    pin_memory:    bool            = PIN_MEMORY,
    image_size:    Tuple[int, int] = IMAGE_SIZE,
    augment_train: bool            = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, and test DataLoaders for frame-based baselines.

    Returns
    -------
    (train_loader, val_loader, test_loader)
    Each yields batches of (frame_tensor, label) where frame is (3, H, W).
    """
    train_ds = FrameDataset(
        split        = "train",
        image_size   = image_size,
        transform    = _train_transform(image_size) if augment_train else _eval_transform(image_size),
        random_frame = True,
    )
    val_ds = FrameDataset(
        split        = "val",
        image_size   = image_size,
        transform    = _eval_transform(image_size),
        random_frame = False,
    )
    test_ds = FrameDataset(
        split        = "test",
        image_size   = image_size,
        transform    = _eval_transform(image_size),
        random_frame = False,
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
