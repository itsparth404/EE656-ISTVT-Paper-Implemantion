"""
Centralised configuration for the ISTVT dataset pipeline.

Change a value here once; every module picks it up automatically.
"""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ── Paths ─────────────────────────────────────────────────────────────────────
CROPPED_FACES_ROOT: Path = PROJECT_ROOT / "cropped_faces"
SPLIT_DIR: Path          = PROJECT_ROOT / "splits"

# ── Label mapping ─────────────────────────────────────────────────────────────
# All manipulation categories are "fake" (label = 1); original is "real" (label = 0)
CATEGORY_LABELS: dict[str, int] = {
    "original":       0,
    "Deepfakes":      1,
    "Face2Face":      1,
    "FaceSwap":       1,
    "NeuralTextures": 1,
}

# ── Sequence parameters ───────────────────────────────────────────────────────
SEQUENCE_LENGTH: int          = 6            # T — consecutive frames per sample
IMAGE_SIZE: tuple[int, int]   = (300, 300)   # (H, W); images are already this size

# ── Normalisation (ImageNet statistics) ───────────────────────────────────────
# Standard mean/std used by most CNN/ViT backbones pre-trained on ImageNet.
NORMALIZE_MEAN: list[float] = [0.485, 0.456, 0.406]
NORMALIZE_STD:  list[float] = [0.229, 0.224, 0.225]

# ── Train / val / test split ratios ───────────────────────────────────────────
TRAIN_RATIO: float = 0.70
VAL_RATIO:   float = 0.15
# TEST_RATIO is implicitly 1 − TRAIN_RATIO − VAL_RATIO = 0.15
RANDOM_SEED: int = 42

# ── DataLoader settings ───────────────────────────────────────────────────────
BATCH_SIZE:  int  = 8
NUM_WORKERS: int  = 4     # set to 0 on Windows if spawn causes issues
PIN_MEMORY:  bool = True  # speeds up CPU→GPU transfer; set False if no GPU
