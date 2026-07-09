"""
models/feed_forward.py

Position-wise Feed-Forward Network (FFN) for the ISTVT transformer block.

Follows the standard transformer FFN design (Vaswani et al. 2017):
  Linear expand  (C -> 4C)
  GELU activation
  Dropout
  Linear project (4C -> C)

For ISTVT: C = 728, hidden = 2912 (4x expansion ratio).

The module operates on the last dimension only, so it handles any prefix
of batch / temporal / spatial dimensions without reshaping.

Input  : (..., C)   e.g. (B, 7, 362, 728)
Output : (..., C)   same shape
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FeedForward(nn.Module):
    """
    Two-layer feed-forward network with GELU activation.

    Parameters
    ----------
    embed_dim  : int    Input and output dimension C.   Default 728.
    mlp_ratio  : int    Hidden dimension multiplier.    Default 4  (-> 2912).
    dropout    : float  Dropout probability.            Default 0.0.
    """

    def __init__(
        self,
        embed_dim: int   = 728,
        mlp_ratio: int   = 4,
        dropout:   float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim  = embed_dim
        self.hidden_dim = int(embed_dim * mlp_ratio)  # 2912

        self.net = nn.Sequential(
            nn.Linear(embed_dim, self.hidden_dim),   # 728  -> 2912
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, embed_dim),   # 2912 -> 728
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (..., C)

        Returns
        -------
        Tensor  (..., C)
        """
        assert x.shape[-1] == self.embed_dim, (
            f"embed_dim mismatch: expected {self.embed_dim}, got {x.shape[-1]}."
        )
        return self.net(x)

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, "
            f"hidden_dim={self.hidden_dim}"
        )
