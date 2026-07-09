"""
ISTVT Interpretability and Visualization Package.

Modules
-------
visualization_utils      : shared helpers (load, denormalize, colormap, overlay, upsample)
attention_rollout        : AttentionRollout — pure rollout (Abnar & Zuidema 2020)
lrp                      : Layer-wise Relevance Propagation rules + ClassifierHeadLRP
deep_taylor              : Deep Taylor Decomposition (Montavon et al. 2017)
relevance_propagation    : ISTVTRelevancePropagator — unified pipeline
spatial_heatmap          : upsample 19×19 → 300×300 and overlay on frames
temporal_heatmap         : per-frame bar chart generation
visualize                : CLI entry point
test_visualization       : smoke tests
"""

from visualization.attention_rollout import AttentionRollout
from visualization.relevance_propagation import ISTVTRelevancePropagator

__all__ = [
    "AttentionRollout",
    "ISTVTRelevancePropagator",
]
