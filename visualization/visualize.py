"""
visualization/visualize.py

ISTVT Interpretability and Visualization Pipeline — CLI Entry Point.

Usage
-----
    # Full pipeline (rollout + gradient — recommended)
    python -m visualization.visualize \\
        --checkpoint checkpoints/best_model.pth \\
        --video_dir  path/to/6_frame_sequence/ \\
        --output_dir results/interpretability/ \\
        --method all

    # Attention rollout only (fastest, no gradients)
    python -m visualization.visualize \\
        --checkpoint checkpoints/best_model.pth \\
        --video_dir  path/to/6_frame_sequence/ \\
        --method rollout

Outputs saved to results/interpretability/
    spatial/
        frame_1_heatmap.png  …  frame_6_heatmap.png
        frame_1_raw_heatmap.png  …
    temporal/
        temporal_relevance.png
    rollout/
        rollout_heatmap.png
    comparisons/
        comparison_grid.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from models.istvt import ISTVT
from utils.checkpoint import load_checkpoint
from utils.seed import set_seed

from visualization.relevance_propagation import ISTVTRelevancePropagator
from visualization.spatial_heatmap import generate_spatial_heatmaps, save_spatial_heatmaps
from visualization.temporal_heatmap import save_temporal_heatmap
from visualization.visualization_utils import (
    apply_colormap,
    ensure_dir,
    load_frames_from_dir,
    overlay_heatmap,
    upsample_map,
)

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ISTVT interpretability and visualization pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(config.CHECKPOINT_DIR / config.BEST_CKPT),
        help="Path to trained ISTVT checkpoint",
    )
    p.add_argument(
        "--video_dir",
        type=str,
        required=True,
        help="Directory with 6 consecutive face-crop images (chronological)",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="results/interpretability",
    )
    p.add_argument(
        "--method",
        type=str,
        choices=["rollout", "gradient", "all"],
        default="all",
        help="Attribution method(s) to run",
    )
    p.add_argument("--colormap",      type=str,   default="jet")
    p.add_argument("--alpha",         type=float, default=0.45,
                   help="Heatmap overlay opacity (0=original, 1=heatmap)")
    p.add_argument("--discard_ratio", type=float, default=0.0,
                   help="Fraction of lowest attention weights to discard")
    p.add_argument("--seed",          type=int,   default=42)
    return p.parse_args()


def _make_rollout_overlays(
    spatial_rollout: torch.Tensor,
    original_frames: List[np.ndarray],
    colormap:        str   = "jet",
    alpha:           float = 0.45,
) -> List[np.ndarray]:
    """Upsample rollout maps and overlay on original frames."""
    H, W   = original_frames[0].shape[:2]
    up     = upsample_map(spatial_rollout, (H, W))   # (1, 6, H, W)
    maps   = up[0].cpu().numpy()                      # (6, H, W)
    return [overlay_heatmap(original_frames[t], maps[t], alpha, colormap)
            for t in range(maps.shape[0])]


def _save_rollout_summary(
    spatial_rollout: torch.Tensor,
    out_dir:         Path,
    colormap:        str = "jet",
) -> Path:
    """Save mean-over-frames rollout as a single summary image."""
    mean_map = spatial_rollout[0].mean(dim=0).cpu().numpy()   # (19, 19)
    up = upsample_map(
        torch.from_numpy(mean_map).unsqueeze(0).unsqueeze(0), (300, 300)
    ).squeeze().numpy()
    coloured = apply_colormap(up, colormap)

    ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(coloured)
    ax.axis("off")
    ax.set_title("Attention Rollout (mean over frames)", fontsize=9)
    plt.tight_layout()
    out_path = out_dir / "rollout_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_comparison_grid(
    original_frames:  List[np.ndarray],
    spatial_overlays: List[np.ndarray],
    rollout_overlays: List[np.ndarray],
    out_path:         Path,
    label:            str,
    prob:             float,
    dpi:              int = 120,
) -> None:
    T   = len(original_frames)
    fig, axes = plt.subplots(T, 3, figsize=(12, 4 * T))

    col_titles = ["Original Frame", "Spatial Heatmap (Fused)", "Attention Rollout"]

    for t in range(T):
        row_imgs = [original_frames[t], spatial_overlays[t], rollout_overlays[t]]
        for c, (ax, img) in enumerate(zip(axes[t], row_imgs)):
            ax.imshow(img)
            ax.axis("off")
            if t == 0:
                ax.set_title(col_titles[c], fontsize=10, fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(f"Frame {t+1}", fontsize=9, rotation=0,
                              labelpad=40, va="center")

    colour = "#e74c3c" if label == "FAKE" else "#2ecc71"
    fig.suptitle(
        f"ISTVT Interpretability  ·  Prediction: {label}  (p={prob:.4f})",
        fontsize=13, fontweight="bold", color=colour, y=1.01,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved comparison grid: %s", out_path)


def main() -> None:
    args = _parse_args()
    set_seed(args.seed)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  [%(levelname)-8s]  %(message)s",
        datefmt="%H:%M:%S",
    )

    device  = config.DEVICE
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)

    logger.info("Loading ISTVT from: %s", args.checkpoint)
    model = ISTVT(
        depth     = config.DEPTH,
        embed_dim = config.EMBED_DIM,
        num_heads = config.NUM_HEADS,
    ).to(device)
    load_checkpoint(Path(args.checkpoint), model, device=device)
    model.eval()
    logger.info("Model loaded.")

    logger.info("Loading frames from: %s", args.video_dir)
    clip, orig_frames = load_frames_from_dir(
        Path(args.video_dir), num_frames=config.SEQUENCE_LENGTH
    )
    logger.info("Loaded %d frames  (clip shape: %s)", len(orig_frames), tuple(clip.shape))

    prop = ISTVTRelevancePropagator(discard_ratio=args.discard_ratio)

    if args.method == "all":
        results = prop.compute_all(model, clip, device)
    else:
        results = prop.compute_rollout(model, clip, device)
        results["label"] = "FAKE" if results["prob"] >= 0.5 else "REAL"

    prob  = results["prob"]
    label = results["label"]
    logger.info("Prediction: %s  (fake_prob=%.4f)", label, prob)
    print(f"\nPrediction : {label}\nFake prob  : {prob:.4f}\n")

    spatial_rollout = results.get("spatial_rollout")
    combined        = results.get("combined")

    # Spatial heatmaps from fused map
    fused_overlays: List[np.ndarray] = []
    if combined is not None:
        fused_overlays = generate_spatial_heatmaps(
            combined, orig_frames, colormap=args.colormap, alpha=args.alpha
        )
        save_spatial_heatmaps(
            fused_overlays,
            out_dir=out_dir / "spatial",
            relevance_maps=combined,
        )

    # Rollout overlay
    rollout_overlays: List[np.ndarray] = []
    if spatial_rollout is not None:
        rollout_overlays = _make_rollout_overlays(
            spatial_rollout, orig_frames, args.colormap, args.alpha
        )
        _save_rollout_summary(spatial_rollout, out_dir / "rollout", args.colormap)

    # Temporal chart
    temporal = results.get("temporal_relevance")
    if temporal is not None:
        save_temporal_heatmap(
            temporal[0], prob, label, out_dir=out_dir / "temporal"
        )

    # Comparison grid
    if fused_overlays and rollout_overlays:
        ensure_dir(out_dir / "comparisons")
        _save_comparison_grid(
            original_frames  = orig_frames,
            spatial_overlays = fused_overlays,
            rollout_overlays = rollout_overlays,
            out_path         = out_dir / "comparisons" / "comparison_grid.png",
            label            = label,
            prob             = prob,
        )

    logger.info("All outputs saved to: %s", out_dir)
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
