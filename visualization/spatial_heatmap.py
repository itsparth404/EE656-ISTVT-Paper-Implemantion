"""
visualization/spatial_heatmap.py

Spatial heatmap generation for ISTVT.

Converts token-level relevance maps (19×19 per frame) into full-resolution
(300×300) heatmaps overlaid on the original face images.

Output files (results/interpretability/spatial/):
    frame_1_heatmap.png  …  frame_6_heatmap.png
    frame_1_raw_heatmap.png  …  (pure coloured map, no overlay)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from visualization.visualization_utils import (
    apply_colormap,
    ensure_dir,
    overlay_heatmap,
    upsample_map,
)

logger = logging.getLogger(__name__)

DEFAULT_SPATIAL_DIR = Path("results") / "interpretability" / "spatial"


def generate_spatial_heatmaps(
    relevance_maps:  torch.Tensor,
    original_frames: List[np.ndarray],
    upsample_size:   Tuple[int, int] = (300, 300),
    colormap:        str             = "jet",
    alpha:           float           = 0.45,
) -> List[np.ndarray]:
    """
    Generate overlaid spatial heatmaps for each frame.

    Parameters
    ----------
    relevance_maps  : (B, T, H_feat, W_feat) or (T, H_feat, W_feat)
                      Token-level relevance (e.g. 19×19 from rollout).
    original_frames : list of T  (H, W, 3) uint8 arrays.
    upsample_size   : target resolution.
    colormap        : matplotlib colormap.
    alpha           : heatmap opacity.

    Returns
    -------
    List of T overlaid heatmap images, each (H, W, 3) uint8.
    """
    if relevance_maps.dim() == 3:
        relevance_maps = relevance_maps.unsqueeze(0)

    B, T, H_feat, W_feat = relevance_maps.shape
    assert T == len(original_frames), (
        f"Frame count mismatch: {T} maps vs {len(original_frames)} images."
    )

    maps_up = upsample_map(relevance_maps, upsample_size)   # (B, T, H_up, W_up)
    maps_np = maps_up[0].cpu().numpy()                       # (T, H_up, W_up)

    overlaid: List[np.ndarray] = []
    for t in range(T):
        frame_map  = maps_np[t]
        orig_frame = original_frames[t]

        if orig_frame.shape[:2] != upsample_size:
            pil = Image.fromarray(orig_frame).resize(upsample_size[::-1], Image.BILINEAR)
            orig_frame = np.array(pil)

        blended = overlay_heatmap(orig_frame, frame_map, alpha=alpha, colormap=colormap)
        overlaid.append(blended)

    return overlaid


def save_spatial_heatmaps(
    heatmaps:        List[np.ndarray],
    out_dir:         Path                    = DEFAULT_SPATIAL_DIR,
    relevance_maps:  Optional[torch.Tensor]  = None,
    dpi:             int                     = 150,
) -> List[Path]:
    """
    Save each spatial heatmap to a PNG file.

    Parameters
    ----------
    heatmaps       : list of T overlaid arrays (from generate_spatial_heatmaps)
    out_dir        : output directory
    relevance_maps : raw (T, 19, 19) maps — also saved as pure coloured heatmap
    dpi            : output DPI

    Returns
    -------
    List of saved file paths.
    """
    out_dir = ensure_dir(Path(out_dir))
    paths: List[Path] = []

    for t, hm in enumerate(heatmaps, start=1):
        fig, ax = plt.subplots(figsize=(4, 4), dpi=dpi)
        ax.imshow(hm)
        ax.axis("off")
        ax.set_title(f"Frame {t} — Spatial Heatmap", fontsize=9, fontweight="bold")
        plt.tight_layout(pad=0.2)
        p = out_dir / f"frame_{t}_heatmap.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
        logger.info("Saved: %s", p)

    if relevance_maps is not None:
        if relevance_maps.dim() == 4:
            relevance_maps = relevance_maps[0]    # (T, H, W)
        maps_np = upsample_map(
            relevance_maps.unsqueeze(0), (300, 300)
        )[0].cpu().numpy()                         # (T, 300, 300)

        for t in range(maps_np.shape[0]):
            coloured = apply_colormap(maps_np[t], "jet")
            fig, ax  = plt.subplots(figsize=(4, 4), dpi=dpi)
            ax.imshow(coloured)
            ax.axis("off")
            ax.set_title(f"Frame {t+1} — Raw Heatmap", fontsize=9)
            plt.tight_layout(pad=0.2)
            p = out_dir / f"frame_{t+1}_raw_heatmap.png"
            fig.savefig(p, bbox_inches="tight")
            plt.close(fig)
            paths.append(p)

    return paths
