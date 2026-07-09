"""
File-discovery and I/O utilities for the frames-based preprocessing pipeline.

All functions are stateless and safe to call from multiple processes.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Image file extensions recognised by the pipeline
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def get_image_files(directory: Path) -> List[Path]:
    """
    Return a sorted list of image files directly inside *directory*.

    Sorting is lexicographic on the filename, which preserves the original
    frame order when frames are named with zero-padded indices
    (e.g. frame_00000.jpg, frame_00013.jpg, …).
    """
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )


def get_all_video_tasks(
    frames_root: Path,
    categories: List[str],
) -> List[Tuple[str, str, List[Path]]]:
    """
    Walk *frames_root* and build a task list for the processing pool.

    Each task is a tuple ``(category, video_name, frame_paths)`` where
    *frame_paths* is the sorted list of image files for that video.

    Categories that do not exist under *frames_root* are skipped with a warning
    so a partial dataset does not abort the run.  Empty video folders are also
    skipped.

    Returns
    -------
    List[Tuple[str, str, List[Path]]]
        Stable, sorted list — same run on the same machine always produces the
        same task order, making results reproducible and easier to resume.
    """
    tasks: List[Tuple[str, str, List[Path]]] = []

    for category in categories:
        cat_dir = frames_root / category

        if not cat_dir.exists():
            logger.warning("Category directory not found, skipping: %s", cat_dir)
            continue

        # Each immediate sub-directory is one video folder
        video_dirs = sorted(d for d in cat_dir.iterdir() if d.is_dir())

        if not video_dirs:
            logger.warning("No video sub-directories found in: %s", cat_dir)
            continue

        logger.info("  [%s] %d video folder(s)", category, len(video_dirs))

        for video_dir in video_dirs:
            frame_paths = get_image_files(video_dir)

            if not frame_paths:
                logger.warning("No image files in video folder, skipping: %s", video_dir)
                continue

            tasks.append((category, video_dir.name, frame_paths))

    return tasks


# ---------------------------------------------------------------------------
# Statistics persistence
# ---------------------------------------------------------------------------

def save_stats(stats: Dict, output_path: Path) -> None:
    """Serialise *stats* to a pretty-printed JSON file at *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    logger.info("Statistics written to: %s", output_path)
