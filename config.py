"""
config.py — Unified configuration for ISTVT training pipeline.

This file is the single source of truth for both training hyper-parameters
and dataset constants.  datasets/istvt_dataset.py imports from 'config' at
runtime; having everything here avoids the name-shadowing conflict that
occurred when two config.py files existed on sys.path simultaneously.
"""

import torch
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR        = PROJECT_ROOT / "logs"

# ── Data ──────────────────────────────────────────────────────────────────────
BATCH_SIZE      = 4
NUM_WORKERS     = 2     # 0 avoids Windows spawn issues; increase on Linux/macOS
SEQUENCE_LENGTH = 6
IMAGE_SIZE      = (300, 300)

# ── Training ──────────────────────────────────────────────────────────────────
NUM_EPOCHS    = 5
WARMUP_EPOCHS = 1        # linear LR warmup before cosine decay

# ── Optimizer (SGD) ───────────────────────────────────────────────────────────
LEARNING_RATE = 5e-4
MOMENTUM      = 0.9
WEIGHT_DECAY  = 1e-4

# ── Model ─────────────────────────────────────────────────────────────────────
DEPTH     = 12
EMBED_DIM = 728
NUM_HEADS = 8
MLP_RATIO = 4
DROPOUT   = 0.1

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Checkpoint filenames ──────────────────────────────────────────────────────
BEST_CKPT       = "best_model.pth"
LAST_CKPT       = "last_model.pth"
INFERENCE_CKPT  = "inference_model.pth"   # weights + arch config; ready for inference

# ── Dataset constants (required by datasets/istvt_dataset.py + dataloaders.py) ─
# These mirror datasets/config.py so that 'from config import ...' resolves here
# regardless of which config.py Python picks up first on sys.path.

CROPPED_FACES_ROOT = PROJECT_ROOT / "cropped_faces"
SPLIT_DIR          = PROJECT_ROOT / "splits"

CATEGORY_LABELS: dict = {
    "original":       0,
    "Deepfakes":      1,
    "Face2Face":      1,
    "FaceSwap":       1,
    "NeuralTextures": 1,
}

TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
RANDOM_SEED  = SEED          # alias used by istvt_dataset.py

PIN_MEMORY   = torch.cuda.is_available()

NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD  = [0.229, 0.224, 0.225]
