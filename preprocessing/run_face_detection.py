"""
ISTVT — Frames-based Face Detection & Cropping Pipeline
========================================================

Entry point for the frames pipeline.  Reads pre-extracted JPG frames from
``extracted_frames/``, detects and crops faces with MTCNN, and writes results
to ``cropped_faces/``.

Usage
-----
    # defaults from config.py
    python run_face_detection.py

    # override device, workers, or paths at the command line
    python run_face_detection.py --workers 4 --device cpu
    python run_face_detection.py --frames /data/frames --output /data/crops

Prerequisites
-------------
    pip install torch torchvision
    pip install facenet-pytorch --no-deps   # --no-deps avoids numpy downgrade
    pip install opencv-python Pillow tqdm
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm

# ---------------------------------------------------------------------------
# Ensure the preprocessing/ directory is on sys.path so that config, utils,
# and face_detector can be imported regardless of the working directory from
# which this script is launched (e.g. project root vs preprocessing/).
# This also allows worker processes spawned with "spawn" to find these modules.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    DEVICE,
    FRAMES_CATEGORIES,
    FRAMES_LOG_FILE,
    FRAMES_ROOT,
    FRAMES_STATS_FILE,
    NUM_WORKERS,
    OUTPUT_ROOT,
)
from face_detector import init_detector, process_video
from utils import get_all_video_tasks, save_stats


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_logging(log_dir: Path) -> None:
    """
    Configure the root logger to write INFO+ messages to both the console and
    a persistent log file inside *log_dir*.

    ``force=True`` replaces any handlers that were added during import,
    ensuring a clean setup even when modules were imported before this call.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / FRAMES_LOG_FILE

    fmt = "%(asctime)s [%(levelname)s] %(processName)s — %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        force=True,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    # Third-party loggers that produce noisy per-detection output
    logging.getLogger("facenet_pytorch").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(
    frames_root: Path  = FRAMES_ROOT,
    output_root: Path  = OUTPUT_ROOT,
    num_workers: int   = NUM_WORKERS,
    device: str        = DEVICE,
) -> None:
    """
    Execute the full face-detection pipeline.

    Parameters
    ----------
    frames_root : Path
        Root of the pre-extracted frames tree (``extracted_frames/``).
    output_root : Path
        Root where cropped faces will be saved (``cropped_faces/``).
    num_workers : int
        Number of parallel worker processes.  Pass ``1`` for single-process
        execution (easiest to debug with a Python debugger or print statements).
    device : str
        PyTorch device string: ``"cuda"`` or ``"cpu"``.
    """
    _setup_logging(output_root)

    wall_t0 = time.perf_counter()

    logger.info("=" * 60)
    logger.info("ISTVT — Face Detection & Cropping  (frames pipeline)")
    logger.info("=" * 60)
    logger.info("Input  (frames) : %s", frames_root.resolve())
    logger.info("Output (crops)  : %s", output_root.resolve())
    logger.info("Device          : %s", device)
    logger.info("Workers         : %d", num_workers)

    # ------------------------------------------------------------------
    # 1. Discover all video tasks
    # ------------------------------------------------------------------
    logger.info("")
    logger.info("Scanning input tree …")
    tasks: List[Tuple[str, str, list]] = get_all_video_tasks(frames_root, FRAMES_CATEGORIES)

    if not tasks:
        logger.error(
            "No frames found under %s.  "
            "Check FRAMES_ROOT and FRAMES_CATEGORIES in config.py.",
            frames_root,
        )
        return

    total_input_frames = sum(len(fp) for _, _, fp in tasks)
    logger.info(
        "Found %d video folder(s) containing %s frame(s) total.",
        len(tasks),
        f"{total_input_frames:,}",
    )

    # Pack output_root into each task tuple so workers are self-contained.
    # Using a plain tuple (picklable) rather than passing output_root separately
    # keeps the pool.imap call simple.
    worker_args: List[Tuple[str, str, list, Path]] = [
        (cat, vid, frames, output_root) for cat, vid, frames in tasks
    ]

    # ------------------------------------------------------------------
    # 2. Process videos — parallel or single-process
    # ------------------------------------------------------------------
    all_stats: List[Dict] = []

    if num_workers > 1:
        # "spawn" is the only safe start-method when CUDA is involved:
        #   - On Windows it is the default, but we set it explicitly.
        #   - On Linux, the default "fork" copies CUDA state into child
        #     processes and causes undefined behaviour.
        # Each spawned worker imports this module fresh and then calls
        # init_detector() exactly once to load the MTCNN weights.
        ctx = mp.get_context("spawn")

        with ctx.Pool(
            processes=num_workers,
            initializer=init_detector,
            initargs=(device,),
        ) as pool:
            for result in tqdm(
                pool.imap_unordered(process_video, worker_args),
                total=len(worker_args),
                desc="Videos",
                unit="video",
                dynamic_ncols=True,
            ):
                all_stats.append(result)

    else:
        # Single-process path: useful for step-through debugging or machines
        # that cannot support multiprocessing (very low RAM, etc.).
        init_detector(device)
        for task in tqdm(
            worker_args,
            desc="Videos",
            unit="video",
            dynamic_ncols=True,
        ):
            all_stats.append(process_video(task))

    # ------------------------------------------------------------------
    # 3. Aggregate statistics
    # ------------------------------------------------------------------
    total_videos   = len(all_stats)
    total_frames   = sum(s["total_frames"]   for s in all_stats)
    total_detected = sum(s["faces_detected"] for s in all_stats)
    total_skipped  = sum(s["frames_skipped"] for s in all_stats)
    failed_videos  = [s["video"] for s in all_stats if s["error"]]
    detection_rate = round(100.0 * total_detected / max(total_frames, 1), 2)
    elapsed        = time.perf_counter() - wall_t0

    summary: Dict = {
        "total_videos_processed":    total_videos,
        "total_frames_processed":    total_frames,
        "total_faces_saved":         total_detected,
        "total_frames_skipped":      total_skipped,
        "detection_rate_pct":        detection_rate,
        "failed_videos_count":       len(failed_videos),
        "failed_videos":             failed_videos,
        "elapsed_seconds":           round(elapsed, 1),
        "config": {
            "frames_root":   str(frames_root),
            "output_root":   str(output_root),
            "device":        device,
            "num_workers":   num_workers,
        },
        "per_video": all_stats,
    }

    stats_path = output_root / FRAMES_STATS_FILE
    save_stats(summary, stats_path)

    # ------------------------------------------------------------------
    # 4. Final summary — printed to console and written to the log
    # ------------------------------------------------------------------
    logger.info("")
    logger.info("=" * 60)
    logger.info("Pipeline complete")
    logger.info("  Total videos processed  : %d", total_videos)
    logger.info("  Total frames processed  : %s", f"{total_frames:,}")
    logger.info("  Total faces saved       : %s", f"{total_detected:,}")
    logger.info("  Total frames skipped    : %s", f"{total_skipped:,}")
    logger.info("  Detection rate          : %.2f%%", detection_rate)
    if failed_videos:
        logger.info("  Videos with errors      : %d", len(failed_videos))
    logger.info("  Time elapsed            : %.1f s", elapsed)
    logger.info("  Stats file              : %s", stats_path)
    logger.info("=" * 60)

    # Also print the key numbers directly to stdout so they appear even when
    # the caller captures the log (e.g. CI/CD pipelines, notebooks).
    print()
    print("=" * 50)
    print(f"  Total videos processed  : {total_videos}")
    print(f"  Total frames processed  : {total_frames:,}")
    print(f"  Total faces saved       : {total_detected:,}")
    print(f"  Total frames skipped    : {total_skipped:,}")
    print("=" * 50)

    if failed_videos:
        logger.warning("Videos that encountered errors (%d):", len(failed_videos))
        for v in failed_videos:
            logger.warning("  %s", v)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ISTVT — face detection and cropping from pre-extracted frames",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--frames", type=Path, default=FRAMES_ROOT, metavar="DIR",
        help="Root directory containing pre-extracted frames (extracted_frames/)",
    )
    p.add_argument(
        "--output", type=Path, default=OUTPUT_ROOT, metavar="DIR",
        help="Root directory where cropped faces will be saved (cropped_faces/)",
    )
    p.add_argument(
        "--workers", type=int, default=NUM_WORKERS, metavar="N",
        help="Number of parallel worker processes (1 = single-process / debug mode)",
    )
    p.add_argument(
        "--device", type=str, default=DEVICE, choices=["cuda", "cpu"],
        help="PyTorch device for MTCNN",
    )
    return p.parse_args()


if __name__ == "__main__":
    # This guard is *required* for the 'spawn' multiprocessing start-method.
    # When a worker process is created, Python re-imports this module from
    # scratch.  Without the guard, run() would be called again inside each
    # worker, creating an infinite process-spawning loop.
    args = _parse_args()
    run(
        frames_root = args.frames,
        output_root = args.output,
        num_workers = args.workers,
        device      = args.device,
    )
