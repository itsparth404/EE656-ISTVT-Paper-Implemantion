"""
ISTVTDataset — PyTorch Dataset for the ISTVT deepfake detection paper.

Temporal sequence sampling (sliding window)
-------------------------------------------
For each video folder the sorted frame list is windowed with stride 1:

    frames : [f0, f1, f2, f3, f4, f5, f6, f7]   (sequence_length = 6)
    →  [f0, f1, f2, f3, f4, f5]   start = 0
       [f1, f2, f3, f4, f5, f6]   start = 1
       [f2, f3, f4, f5, f6, f7]   start = 2

Each sequence is a ``(T, C, H, W)`` float32 tensor.  The temporal axis T
is placed first so ISTVT's spatial-temporal transformer can treat it as the
sequence dimension without any extra permutation.

Label convention
----------------
    original  → 0   (real)
    all others → 1  (fake)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Ensure sibling modules are importable from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    CATEGORY_LABELS,
    CROPPED_FACES_ROOT,
    IMAGE_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    RANDOM_SEED,
    SEQUENCE_LENGTH,
    SPLIT_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
)
from split_utils import get_splits

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


# ── Default transform ─────────────────────────────────────────────────────────

def _build_transform(image_size: Tuple[int, int]) -> transforms.Compose:
    """
    Base transform applied to every PIL frame.

    Resize is a no-op when the image is already ``image_size``, but keeps
    the pipeline robust if frames of a different resolution are passed in.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),                                   # uint8 [0,255] → float32 [0,1]
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class ISTVTDataset(Dataset):
    """
    Sliding-window temporal sequence dataset for ISTVT deepfake detection.

    Parameters
    ----------
    split : str
        One of ``"train"``, ``"val"``, ``"test"``.
    cropped_faces_root : Path
        Root of the ``cropped_faces/`` directory produced by the preprocessing
        pipeline.
    sequence_length : int
        Number of consecutive frames per returned sample (T dimension).
        Default: 6.
    image_size : tuple[int, int]
        Target ``(height, width)`` after ``transforms.Resize``.
        Default: ``(300, 300)``.
    transform : callable, optional
        Applied independently to every PIL frame before stacking.  Defaults
        to ``ToTensor + ImageNet normalisation``.
    category_labels : dict[str, int], optional
        Maps category folder names to integer labels.
        Defaults to ``CATEGORY_LABELS`` from ``config.py``.
    split_dir : Path, optional
        Directory containing (or to receive) ``train.csv``, ``val.csv``,
        ``test.csv``.  Default: ``splits/`` at the project root.

    Examples
    --------
    >>> ds = ISTVTDataset(split="train")
    >>> sample, label = ds[0]
    >>> sample.shape
    torch.Size([6, 3, 300, 300])
    """

    def __init__(
        self,
        split: str,
        cropped_faces_root: Path                  = CROPPED_FACES_ROOT,
        sequence_length: int                      = SEQUENCE_LENGTH,
        image_size: Tuple[int, int]               = IMAGE_SIZE,
        transform: Optional[Callable]             = None,
        category_labels: Optional[Dict[str, int]] = None,
        split_dir: Path                           = SPLIT_DIR,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(
                f"split must be 'train', 'val', or 'test'; got '{split}'"
            )

        self.split              = split
        self.cropped_faces_root = Path(cropped_faces_root)
        self.sequence_length    = sequence_length
        self.image_size         = image_size
        self.transform          = transform or _build_transform(image_size)
        self.category_labels    = category_labels or dict(CATEGORY_LABELS)

        # ── Discover which videos belong to this split ────────────────────
        all_splits = get_splits(
            cropped_faces_root = self.cropped_faces_root,
            categories         = list(self.category_labels),
            split_dir          = Path(split_dir),
            train_ratio        = TRAIN_RATIO,
            val_ratio          = VAL_RATIO,
            seed               = RANDOM_SEED,
        )
        video_pairs = all_splits[split]   # list of (category, video_name)

        # ── Build sliding-window sequence index ───────────────────────────
        # Cache sorted frame paths per video so __getitem__ only does I/O,
        # not directory scans, and keeps file handles closed between calls.
        self._frame_lists: Dict[Tuple[str, str], List[Path]] = {}

        # Flat index: one entry per sequence → (category, video_name, start, label)
        self.sequences: List[Tuple[str, str, int, int]] = []

        n_skipped = 0
        for category, video_name in video_pairs:
            video_dir = self.cropped_faces_root / category / video_name
            if not video_dir.exists():
                logger.warning("Video directory missing, skipping: %s", video_dir)
                n_skipped += 1
                continue

            frames = sorted(
                p for p in video_dir.iterdir()
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            )

            if len(frames) < sequence_length:
                # Video too short to form even a single sequence
                logger.debug(
                    "Skipping %s/%s — only %d frame(s), need %d",
                    category, video_name, len(frames), sequence_length,
                )
                n_skipped += 1
                continue

            label = self.category_labels[category]
            self._frame_lists[(category, video_name)] = frames

            # Sliding window: n_sequences = len(frames) − T + 1
            for start in range(len(frames) - sequence_length + 1):
                self.sequences.append((category, video_name, start, label))

        if n_skipped:
            logger.warning("%d video(s) skipped (missing dir or too few frames)", n_skipped)

        logger.info(
            "[%s split]  %d video(s)  →  %d sequence(s)",
            split, len(self._frame_lists), len(self.sequences),
        )

    # ── Dataset interface ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        """Total number of sequences across all videos in this split."""
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Load and return one temporal sequence.

        Parameters
        ----------
        idx : int
            Index into the flat sequence list.

        Returns
        -------
        frames : torch.Tensor
            Shape ``(T, C, H, W)`` — float32, normalised to ImageNet stats.
        label : int
            ``0`` for real, ``1`` for fake.
        """
        category, video_name, start, label = self.sequences[idx]
        frame_paths = self._frame_lists[(category, video_name)]

        frame_tensors: List[torch.Tensor] = []
        for offset in range(self.sequence_length):
            img = Image.open(frame_paths[start + offset]).convert("RGB")
            frame_tensors.append(self.transform(img))   # → (C, H, W)

        # Stack on a new leading dimension → (T, C, H, W)
        return torch.stack(frame_tensors, dim=0), label

    # ── Inspection helpers ─────────────────────────────────────────────────────

    def class_distribution(self) -> Dict[int, int]:
        """Return ``{label: sequence_count}`` over all sequences."""
        counts: Dict[int, int] = {}
        for *_, label in self.sequences:
            counts[label] = counts.get(label, 0) + 1
        return counts

    def print_stats(self) -> None:
        """Print a concise summary of this split to stdout."""
        dist  = self.class_distribution()
        total = len(self.sequences)
        real  = dist.get(0, 0)
        fake  = dist.get(1, 0)

        print(f"\n{'-' * 52}")
        print(f"  Split             : {self.split}")
        print(f"  Videos            : {len(self._frame_lists):>6,}")
        print(f"  Sequences (total) : {total:>6,}")
        print(f"  Class distribution:")
        print(f"    Real  (label=0) : {real:>6,}  ({100*real/max(total,1):.1f}%)")
        print(f"    Fake  (label=1) : {fake:>6,}  ({100*fake/max(total,1):.1f}%)")
        print(f"{'-' * 52}")
