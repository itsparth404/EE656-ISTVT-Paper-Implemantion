"""
visualization/temporal_heatmap.py

Temporal heatmap (bar chart) for ISTVT.

High bars indicate that the model found stronger evidence of manipulation
in those frames (directly or through SelfSubtract inter-frame residuals).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from visualization.visualization_utils import ensure_dir, normalize_heatmap

logger = logging.getLogger(__name__)

DEFAULT_TEMPORAL_DIR = Path("results") / "interpretability" / "temporal"


def generate_temporal_heatmap(
    frame_relevance: torch.Tensor,
    prediction_prob: float,
    label:           str                  = "FAKE",
    frame_labels:    Optional[List[str]]  = None,
) -> plt.Figure:
    """
    Create a bar chart of per-frame temporal relevance.

    Parameters
    ----------
    frame_relevance : (T,) or (1, T)
    prediction_prob : model's fake probability
    label           : 'FAKE' or 'REAL'
    frame_labels    : list of T strings for x-axis labels

    Returns
    -------
    matplotlib Figure
    """
    if frame_relevance.dim() == 2:
        frame_relevance = frame_relevance[0]

    T      = frame_relevance.shape[0]
    rel_np = normalize_heatmap(frame_relevance.cpu().numpy())

    if frame_labels is None:
        frame_labels = [f"Frame {i+1}" for i in range(T)]

    colour      = "#e74c3c" if label == "FAKE" else "#2ecc71"
    bar_colours = [plt.cm.Reds(0.4 + 0.6 * float(v)) for v in rel_np]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars    = ax.bar(frame_labels, rel_np, color=bar_colours,
                     edgecolor="white", linewidth=0.8, zorder=2)

    for bar, val in zip(bars, rel_np):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=8,
        )

    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Frame Index", fontsize=11)
    ax.set_ylabel("Normalised Relevance", fontsize=11)
    ax.set_title(
        f"Temporal Relevance  ·  Prediction: {label}  (p={prediction_prob:.4f})",
        fontsize=12, fontweight="bold", color=colour,
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    sm   = plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Relevance", fontsize=9)

    fig.tight_layout()
    return fig


def save_temporal_heatmap(
    frame_relevance: torch.Tensor,
    prediction_prob: float,
    label:           str  = "FAKE",
    out_dir:         Path = DEFAULT_TEMPORAL_DIR,
    filename:        str  = "temporal_relevance.png",
    dpi:             int  = 150,
) -> Path:
    """
    Generate and save the temporal relevance bar chart.

    Returns
    -------
    Path to saved file.
    """
    out_dir  = ensure_dir(Path(out_dir))
    fig      = generate_temporal_heatmap(frame_relevance, prediction_prob, label)
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved temporal heatmap: %s", out_path)
    return out_path


def generate_temporal_comparison(
    frame_relevances: List[torch.Tensor],
    method_names:     List[str],
    prediction_prob:  float,
    label:            str = "FAKE",
) -> plt.Figure:
    """Side-by-side comparison of temporal relevance from multiple methods."""
    n_methods = len(frame_relevances)
    T         = frame_relevances[0].shape[-1]
    x_labels  = [f"F{i+1}" for i in range(T)]

    fig, axes = plt.subplots(1, n_methods, figsize=(4 * n_methods, 3.5), sharey=True)
    if n_methods == 1:
        axes = [axes]

    for ax, rel, name in zip(axes, frame_relevances, method_names):
        if rel.dim() == 2:
            rel = rel[0]
        rel_np = normalize_heatmap(rel.cpu().numpy())
        ax.bar(x_labels, rel_np,
               color=[plt.cm.Reds(0.4 + 0.6 * float(v)) for v in rel_np],
               edgecolor="white")
        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.set_ylim(0, 1.2)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Temporal Relevance Comparison  ·  {label} (p={prediction_prob:.3f})",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    return fig
