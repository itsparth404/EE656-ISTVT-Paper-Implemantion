"""
Video-level train / val / test split utilities.

Splits are always performed at the *video* level — not the frame or sequence
level — to prevent data leakage.  Sequences from the same video will never
appear in both train and val/test sets.

CSV format
----------
Each split file (train.csv, val.csv, test.csv) has two columns:

    category,video
    original,000
    Deepfakes,001
    ...

If all three CSV files exist in ``split_dir`` they are loaded directly so
that results remain reproducible across runs.  Otherwise new splits are
created, shuffled with a fixed seed, and written to disk.
"""

from __future__ import annotations

import csv
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Type alias: a list of (category_name, video_folder_name) pairs
VideoList = List[Tuple[str, str]]


# ── CSV I/O ───────────────────────────────────────────────────────────────────

def _load_csv(path: Path) -> VideoList:
    """Read (category, video) pairs from a two-column CSV file."""
    rows: VideoList = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append((row["category"], row["video"]))
    logger.info("Loaded %d videos from %s", len(rows), path.name)
    return rows


def _save_csv(rows: VideoList, path: Path) -> None:
    """Write (category, video) pairs to a two-column CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["category", "video"])
        writer.writeheader()
        for category, video in rows:
            writer.writerow({"category": category, "video": video})
    logger.info("Saved split → %s  (%d videos)", path.name, len(rows))


# ── Main split function ────────────────────────────────────────────────────────

def get_splits(
    cropped_faces_root: Path,
    categories: List[str],
    split_dir: Path,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, VideoList]:
    """
    Return train / val / test video lists.

    Parameters
    ----------
    cropped_faces_root : Path
        Root of the ``cropped_faces/`` directory.
    categories : list[str]
        Category folder names to scan (e.g. ["original", "Deepfakes", ...]).
    split_dir : Path
        Directory where split CSVs are read from / written to.
    train_ratio : float
        Fraction of videos assigned to training (e.g. 0.70).
    val_ratio : float
        Fraction assigned to validation (e.g. 0.15).
        The remaining fraction goes to test.
    seed : int
        RNG seed — guarantees the same shuffle on every run.

    Returns
    -------
    dict
        Keys "train", "val", "test"; each maps to a VideoList.
    """
    csv_paths: Dict[str, Path] = {
        "train": split_dir / "train.csv",
        "val":   split_dir / "val.csv",
        "test":  split_dir / "test.csv",
    }

    # ── Load pre-existing splits (reproducibility) ────────────────────────
    if all(p.exists() for p in csv_paths.values()):
        logger.info("Loading pre-existing splits from: %s", split_dir)
        return {name: _load_csv(path) for name, path in csv_paths.items()}

    # ── Discover all video folders across every category ──────────────────
    all_videos: VideoList = []
    for category in categories:
        cat_dir = cropped_faces_root / category
        if not cat_dir.exists():
            logger.warning("Category directory not found, skipping: %s", cat_dir)
            continue
        video_dirs = sorted(d for d in cat_dir.iterdir() if d.is_dir())
        for video_dir in video_dirs:
            all_videos.append((category, video_dir.name))
        logger.info("  [%s] %d video(s)", category, len(video_dirs))

    if not all_videos:
        raise RuntimeError(
            f"No video folders found under {cropped_faces_root}. "
            "Run the face-cropping pipeline (run_face_detection.py) first."
        )

    # ── Reproducible shuffle ──────────────────────────────────────────────
    rng = random.Random(seed)
    rng.shuffle(all_videos)

    n       = len(all_videos)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    splits: Dict[str, VideoList] = {
        "train": all_videos[:n_train],
        "val":   all_videos[n_train : n_train + n_val],
        "test":  all_videos[n_train + n_val :],
    }

    # Persist so the next run loads from CSV (identical ordering guaranteed)
    for name, rows in splits.items():
        _save_csv(rows, csv_paths[name])

    logger.info(
        "Created splits — train: %d | val: %d | test: %d videos",
        len(splits["train"]), len(splits["val"]), len(splits["test"]),
    )
    return splits
