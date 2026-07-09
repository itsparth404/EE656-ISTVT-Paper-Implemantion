"""
Centralised configuration for the ISTVT preprocessing pipelines.

Two pipelines share this file:
  • Video pipeline  — face_detection.py    reads from DATASET_ROOT (raw .mp4 files)
  • Frames pipeline — run_face_detection.py reads from FRAMES_ROOT (pre-extracted JPGs)

Change a value here once; every module picks it up automatically.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root — derived from this file's location so paths work regardless
# of the working directory used when running a script.
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ===========================================================================
# VIDEO PIPELINE  (face_detection.py)
# ===========================================================================

# Where the raw FaceForensics++ videos live
DATASET_ROOT: Path = PROJECT_ROOT / "FaceForensics++_C23"

# Categories present in the video dataset
VIDEO_CATEGORIES: list[str] = [
    "original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "DeepFakeDetection",   # present in C23 release — comment out if absent
    "FaceShifter",         # present in C23 release — comment out if absent
]

# Target sampling rate when extracting frames from video
TARGET_FPS: float = 30.0

# Log / stats filenames for the video pipeline
VIDEO_STATS_FILE: str = "video_pipeline_stats.json"
VIDEO_LOG_FILE:   str = "video_pipeline.log"

# ===========================================================================
# FRAMES PIPELINE  (run_face_detection.py)
# ===========================================================================

# Root directory that contains pre-extracted frames
FRAMES_ROOT: Path = PROJECT_ROOT / "extracted_frames"

# Categories present inside FRAMES_ROOT (discovered at runtime and cross-checked)
FRAMES_CATEGORIES: list[str] = [
    "original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]

# Log / stats filenames for the frames pipeline
FRAMES_STATS_FILE: str = "frames_pipeline_stats.json"
FRAMES_LOG_FILE:   str = "frames_pipeline.log"

# ===========================================================================
# SHARED OUTPUT
# ===========================================================================

# Root directory where both pipelines write their cropped face images
OUTPUT_ROOT: Path = PROJECT_ROOT / "cropped_faces"

# ===========================================================================
# MTCNN FACE DETECTOR  (shared by both pipelines)
# ===========================================================================

# Smallest face (pixels) MTCNN will attempt to detect.
# Lower values find tiny faces but increase computation time.
MTCNN_MIN_FACE_SIZE: int = 40

# Cascade confidence thresholds for the three MTCNN stages (P-Net, R-Net, O-Net)
MTCNN_THRESHOLDS: list[float] = [0.6, 0.7, 0.7]

# Image-pyramid scale factor — controls how aggressively the image is down-scaled
MTCNN_FACTOR: float = 0.709

# ===========================================================================
# FACE CROPPING  (shared by both pipelines)
# ===========================================================================

# Each side of the detected bounding box is expanded by this fraction.
# 0.25 → 25 % padding on every side, giving context around the face.
CROP_EXPANSION: float = 0.25

# Every saved face crop is resized to this (width, height) in pixels.
OUTPUT_SIZE: tuple[int, int] = (300, 300)

# JPEG save quality (1 – 95).  95 is near-lossless.
JPEG_QUALITY: int = 95

# ===========================================================================
# PROCESSING  (shared by both pipelines)
# ===========================================================================

# PyTorch device for MTCNN.  Falls back to "cpu" automatically if CUDA is absent.
DEVICE: str = "cuda"

# Parallel worker processes.
# • Set to 1 to disable multiprocessing (simplest for debugging).
# • With CUDA, keep ≤ 2 to avoid GPU OOM; CPU-only can safely use 4–8.
NUM_WORKERS: int = 2

# ---------------------------------------------------------------------------
# Legacy aliases — kept so the existing video pipeline (face_detection.py)
# continues to import CATEGORIES, STATS_FILE, and LOG_FILE without changes.
# ---------------------------------------------------------------------------
CATEGORIES  = VIDEO_CATEGORIES
STATS_FILE  = VIDEO_STATS_FILE
LOG_FILE    = VIDEO_LOG_FILE
