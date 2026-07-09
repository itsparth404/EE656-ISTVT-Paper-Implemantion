"""
inference.py — Single-clip deepfake inference on 6 cropped face images.

Usage
-----
    python inference.py face1.jpg face2.jpg face3.jpg face4.jpg face5.jpg face6.jpg
    python inference.py *.jpg --checkpoint checkpoints/best_model.pth --threshold 0.5

Output
------
    Probability : 0.9213
    Prediction  : FAKE

The six images should be consecutive face crops from the same video clip,
ordered chronologically (same ordering the dataset uses during training).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from models.istvt import ISTVT
from utils.checkpoint import load_checkpoint


# ── Image transform (matches eval split in dataloaders.py) ───────────────────

_TRANSFORM = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225],
    ),
])


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_clip(image_paths: List[str]) -> torch.Tensor:
    """
    Load 6 face-crop images and stack into a model-ready tensor.

    Parameters
    ----------
    image_paths : list of 6 file paths (jpg / png)

    Returns
    -------
    Tensor  (1, 6, 3, 300, 300)   — batch of one clip
    """
    if len(image_paths) != config.SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected exactly {config.SEQUENCE_LENGTH} images, "
            f"got {len(image_paths)}."
        )
    frames = [_TRANSFORM(Image.open(p).convert("RGB")) for p in image_paths]
    clip   = torch.stack(frames, dim=0).unsqueeze(0)   # (1, 6, 3, 300, 300)
    return clip


def run_inference(
    model:     torch.nn.Module,
    clip:      torch.Tensor,
    device:    str,
    threshold: float = 0.5,
) -> tuple[float, str]:
    """
    Run forward pass and return (probability, label).

    Parameters
    ----------
    model     : ISTVT model (eval mode)
    clip      : Tensor (1, 6, 3, 300, 300)
    device    : 'cuda' or 'cpu'
    threshold : sigmoid threshold for FAKE decision

    Returns
    -------
    (fake_probability : float, label : 'REAL' | 'FAKE')
    """
    model.eval()
    with torch.no_grad():
        logit = model(clip.to(device))             # (1, 1)
        prob  = torch.sigmoid(logit).item()
    label = "FAKE" if prob >= threshold else "REAL"
    return prob, label


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ISTVT inference on 6 face-crop images."
    )
    parser.add_argument(
        "images",
        nargs=6,
        metavar="IMAGE",
        help="Paths to 6 consecutive face-crop images (chronological order).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(config.CHECKPOINT_DIR / config.BEST_CKPT),
        help="Path to model checkpoint (default: checkpoints/best_model.pth).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Sigmoid threshold for FAKE decision (default: 0.5).",
    )
    args = parser.parse_args()

    device    = config.DEVICE
    ckpt_path = Path(args.checkpoint)

    # Validate inputs
    for img_path in args.images:
        if not Path(img_path).exists():
            print(f"Image not found: {img_path}")
            sys.exit(1)

    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    # Load model
    model = ISTVT(
        depth     = config.DEPTH,
        embed_dim = config.EMBED_DIM,
        num_heads = config.NUM_HEADS,
    ).to(device)

    load_checkpoint(ckpt_path, model, device=device)

    # Load clip and predict
    clip = load_clip(args.images)
    prob, label = run_inference(model, clip, device, threshold=args.threshold)

    print()
    print(f"Probability : {prob:.4f}")
    print(f"Prediction  : {label}")
    print()


if __name__ == "__main__":
    main()
