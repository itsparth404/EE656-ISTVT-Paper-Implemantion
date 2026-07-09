"""
Face detection and cropping logic for the frames-based preprocessing pipeline.

Design notes
------------
• MTCNN is instantiated *inside each worker process* via ``init_detector()``,
  which is registered as the pool initialiser.  This approach avoids:
    – Pickling a PyTorch model across process boundaries (not supported).
    – Re-creating the model for every task (would be very slow).

• ``process_video()`` is the unit of work dispatched to each worker.  One call
  handles all frames in a single video folder.  This granularity keeps IPC
  overhead low while giving the pool enough tasks to balance load.

• All exceptions inside ``process_video()`` are caught per-frame so a single
  corrupted image never aborts the processing of its siblings.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# Ensure sibling modules are importable when this module is imported inside a
# spawned worker process (worker re-imports the module from scratch).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    CROP_EXPANSION,
    JPEG_QUALITY,
    MTCNN_FACTOR,
    MTCNN_MIN_FACE_SIZE,
    MTCNN_THRESHOLDS,
    OUTPUT_SIZE,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Worker-local MTCNN instance
# Created once per worker process; never shared across processes.
# ---------------------------------------------------------------------------
_detector = None


def init_detector(device: str) -> None:
    """
    Initialise MTCNN inside the current process.

    Called once per worker by ``multiprocessing.Pool(initializer=init_detector,
    initargs=(device,))``.  The resulting detector is stored in the module-level
    ``_detector`` variable and reused for every task the worker receives.

    Parameters
    ----------
    device : str
        ``"cuda"`` or ``"cpu"``.  Falls back to CPU automatically when a GPU
        is requested but unavailable (e.g. the machine has no NVIDIA card).
    """
    global _detector

    # Deferred import: keeps the top-level import of this module lightweight
    # and avoids importing PyTorch in the main process before the pool is created.
    from facenet_pytorch import MTCNN  # type: ignore
    import torch

    resolved_device = device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available — falling back to CPU")
        resolved_device = "cpu"

    _detector = MTCNN(
        # keep_all=True: .detect() returns every candidate bounding box so we
        # can choose the largest face rather than the highest-confidence face.
        keep_all=True,
        min_face_size=MTCNN_MIN_FACE_SIZE,
        thresholds=MTCNN_THRESHOLDS,
        factor=MTCNN_FACTOR,
        # post_process=False: we never call __call__; only .detect() is used.
        post_process=False,
        device=resolved_device,
    )

    # Silence the verbose per-detection log lines from facenet_pytorch
    logging.getLogger("facenet_pytorch").setLevel(logging.WARNING)
    logger.debug("Detector initialised on device=%s", resolved_device)


# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------

def _expand_bbox(
    x1: float, y1: float, x2: float, y2: float,
    expansion: float,
    img_w: int, img_h: int,
) -> Tuple[int, int, int, int]:
    """
    Pad a bounding box by *expansion* fraction on every side and clamp to the
    image canvas.

    For example, with ``expansion=0.25`` a 100 × 80 box becomes 150 × 120
    (25 extra pixels on each of the four sides) — or less if the box is near
    an image edge.

    Returns integer pixel coordinates safe to use as NumPy slice indices.
    """
    w = x2 - x1
    h = y2 - y1

    nx1 = max(0,     int(x1 - w * expansion))
    ny1 = max(0,     int(y1 - h * expansion))
    nx2 = min(img_w, int(x2 + w * expansion))
    ny2 = min(img_h, int(y2 + h * expansion))

    return nx1, ny1, nx2, ny2


# ---------------------------------------------------------------------------
# Single-frame detection
# ---------------------------------------------------------------------------

def detect_and_crop(frame_rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect faces in *frame_rgb*, keep the largest one, expand its bounding box
    by ``CROP_EXPANSION`` on each side, and return a resized RGB crop.

    Parameters
    ----------
    frame_rgb : np.ndarray
        uint8 array of shape ``(H, W, 3)`` in **RGB** channel order.

    Returns
    -------
    np.ndarray | None
        Cropped and resized face as uint8 RGB array of shape
        ``OUTPUT_SIZE + (3,)``, or ``None`` if:
          – no face was detected,
          – the selected bounding box is degenerate (w ≤ 0 or h ≤ 0),
          – the resulting crop is empty after clamping.
    """
    img_h, img_w = frame_rgb.shape[:2]

    # MTCNN.detect() accepts PIL images.  It returns:
    #   boxes  – ndarray (N, 4) with [x1, y1, x2, y2] in pixel coords, or None
    #   probs  – ndarray (N,)  with detection confidence scores
    boxes, _probs = _detector.detect(Image.fromarray(frame_rgb))

    if boxes is None or len(boxes) == 0:
        return None  # no face in this frame

    # Select the face that occupies the most area in the image.
    # Using area rather than confidence avoids discarding a large subject face
    # in favour of a small background face with a marginally higher score.
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    x1, y1, x2, y2 = boxes[int(np.argmax(areas))]

    # Reject degenerate boxes (can occur near image edges with noisy detections)
    if x2 <= x1 or y2 <= y1:
        return None

    # Expand and clamp
    nx1, ny1, nx2, ny2 = _expand_bbox(x1, y1, x2, y2, CROP_EXPANSION, img_w, img_h)

    crop = frame_rgb[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        return None

    # Bilinear interpolation is a good trade-off between quality and speed
    return cv2.resize(crop, OUTPUT_SIZE, interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Per-video worker function
# ---------------------------------------------------------------------------

def process_video(
    args: Tuple[str, str, List[Path], Path],
) -> Dict:
    """
    Detect and crop faces for every frame in one video folder.

    This function runs inside a worker process.  It is intentionally free of
    shared state — all inputs arrive via *args* and the result is returned as
    a plain dict so it can be pickled back to the main process.

    Parameters
    ----------
    args : tuple
        ``(category, video_name, frame_paths, output_root)``

          category    – dataset split name, e.g. ``"original"``
          video_name  – folder name, e.g. ``"000"``
          frame_paths – sorted list of ``Path`` objects for every frame
          output_root – root of the ``cropped_faces/`` tree

    Returns
    -------
    dict
        Keys:
          video          – ``"category/video_name"`` identifier
          total_frames   – number of image files found
          faces_detected – frames where a face was successfully cropped
          frames_skipped – frames where no face was detected or an error occurred
          error          – error message if the entire video failed, else None
    """
    category, video_name, frame_paths, output_root = args

    stats: Dict = {
        "video":          f"{category}/{video_name}",
        "total_frames":   len(frame_paths),
        "faces_detected": 0,
        "frames_skipped": 0,
        "error":          None,
    }

    try:
        save_dir: Path = output_root / category / video_name
        save_dir.mkdir(parents=True, exist_ok=True)

        for frame_path in frame_paths:
            try:
                # Read the frame.  cv2.imread returns BGR; convert for MTCNN.
                bgr = cv2.imread(str(frame_path))
                if bgr is None:
                    # imread returns None for corrupted or unreadable files
                    logger.warning("Unreadable frame, skipping: %s", frame_path.name)
                    stats["frames_skipped"] += 1
                    continue

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                crop_rgb = detect_and_crop(rgb)

                if crop_rgb is None:
                    stats["frames_skipped"] += 1
                    continue

                # Preserve the original filename so downstream code can
                # correlate crops back to the source frames by name.
                out_path = save_dir / frame_path.name
                bgr_crop = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(
                    str(out_path),
                    bgr_crop,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                stats["faces_detected"] += 1

            except Exception as frame_exc:
                # Per-frame isolation: one bad frame must not kill the video
                logger.error(
                    "Error on frame %s: %s", frame_path.name, frame_exc, exc_info=True
                )
                stats["frames_skipped"] += 1

    except Exception as video_exc:
        # Unexpected error at the video level (e.g. mkdir failure)
        logger.error(
            "Fatal error processing %s/%s: %s",
            category, video_name, video_exc, exc_info=True,
        )
        stats["error"] = str(video_exc)

    return stats
