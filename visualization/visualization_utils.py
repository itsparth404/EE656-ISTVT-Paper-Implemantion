"""
visualization/visualization_utils.py

Shared utility functions for the ISTVT interpretability pipeline.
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
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

IMAGE_SIZE = (300, 300)


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_frames_from_dir(
    frame_dir: Path,
    num_frames: int = 6,
) -> Tuple[torch.Tensor, List[np.ndarray]]:
    """
    Load `num_frames` images from a directory in sorted order.

    Parameters
    ----------
    frame_dir  : directory containing image files (.png / .jpg / .jpeg)
    num_frames : number of frames to load

    Returns
    -------
    clip        : (1, T, 3, 300, 300) model-ready tensor
    orig_frames : list of T  (300, 300, 3) uint8 arrays for visualization
    """
    frame_dir = Path(frame_dir)
    exts  = {".png", ".jpg", ".jpeg"}
    paths = sorted(p for p in frame_dir.iterdir() if p.suffix.lower() in exts)

    if len(paths) < num_frames:
        raise ValueError(
            f"Need at least {num_frames} frames in {frame_dir}, found {len(paths)}."
        )

    if len(paths) == num_frames:
        selected = paths
    else:
        indices  = [int(i * (len(paths) - 1) / (num_frames - 1)) for i in range(num_frames)]
        selected = [paths[i] for i in indices]

    transform    = get_eval_transform()
    orig_frames: List[np.ndarray] = []
    tensors: List[torch.Tensor]   = []

    for p in selected:
        img = Image.open(p).convert("RGB")
        img_resized = img.resize(IMAGE_SIZE[::-1], Image.BILINEAR)
        orig_frames.append(np.array(img_resized, dtype=np.uint8))
        tensors.append(transform(img))

    clip = torch.stack(tensors, dim=0).unsqueeze(0)   # (1, 6, 3, 300, 300)
    return clip, orig_frames


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalisation and convert to uint8.

    Parameters
    ----------
    tensor : (3, H, W) or (1, 3, H, W)

    Returns
    -------
    (H, W, 3) uint8
    """
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    img = tensor.cpu() * _STD + _MEAN
    img = img.clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def normalize_heatmap(heatmap: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalise a heatmap to [0, 1]."""
    vmin, vmax = heatmap.min(), heatmap.max()
    return (heatmap - vmin) / (vmax - vmin + eps)


def apply_colormap(heatmap: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """
    Apply a matplotlib colormap to a normalised [0,1] grayscale heatmap.

    Parameters
    ----------
    heatmap  : (H, W) float in [0, 1]
    colormap : matplotlib colormap name

    Returns
    -------
    (H, W, 3) uint8
    """
    heatmap = normalize_heatmap(heatmap)
    cmap    = plt.get_cmap(colormap)
    rgb     = cmap(heatmap)[:, :, :3]
    return (rgb * 255).astype(np.uint8)


def overlay_heatmap(
    image:    np.ndarray,
    heatmap:  np.ndarray,
    alpha:    float = 0.45,
    colormap: str   = "jet",
) -> np.ndarray:
    """
    Blend a heatmap with an RGB image.

    Parameters
    ----------
    image    : (H, W, 3) uint8
    heatmap  : (H, W) float relevance map (any range)
    alpha    : heatmap opacity (0=full original, 1=full heatmap)
    colormap : matplotlib colormap

    Returns
    -------
    (H, W, 3) uint8 blended image
    """
    hm_colour = apply_colormap(heatmap, colormap).astype(np.float32)
    img_f     = image.astype(np.float32)
    blended   = (1 - alpha) * img_f + alpha * hm_colour
    return blended.clip(0, 255).astype(np.uint8)


def upsample_map(
    maps:        torch.Tensor,
    target_size: Tuple[int, int],
    mode:        str = "bilinear",
) -> torch.Tensor:
    """
    Upsample a batch of spatial maps.

    Parameters
    ----------
    maps        : (B, T, H_in, W_in) or (H_in, W_in)
    target_size : (H_out, W_out)
    mode        : interpolation mode

    Returns
    -------
    (B, T, H_out, W_out)
    """
    squeeze_result = False
    if maps.dim() == 2:
        maps = maps.unsqueeze(0).unsqueeze(0)
        squeeze_result = True

    B, T, H, W = maps.shape
    flat = maps.reshape(B * T, 1, H, W).float()
    up   = F.interpolate(flat, size=target_size, mode=mode, align_corners=False)
    result = up.reshape(B, T, *target_size)

    if squeeze_result:
        result = result.squeeze(0).squeeze(0)
    return result


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if needed. Returns the path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_side_by_side(
    images:  List[np.ndarray],
    titles:  Optional[List[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
) -> plt.Figure:
    """Side-by-side comparison figure from a list of (H, W, 3) uint8 arrays."""
    n = len(images)
    if figsize is None:
        figsize = (4 * n, 4)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for i, (ax, img) in enumerate(zip(axes, images)):
        ax.imshow(img)
        ax.axis("off")
        if titles and i < len(titles):
            ax.set_title(titles[i], fontsize=10, fontweight="bold")
    fig.tight_layout(pad=0.5)
    return fig
