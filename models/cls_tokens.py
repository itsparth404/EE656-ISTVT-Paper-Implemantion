"""
models/cls_tokens.py

Spatial and Temporal CLS token insertion for ISTVT.

CLS tokens follow the BERT / ViT convention: a single learnable vector is
prepended to the sequence so the transformer can write a global summary into
it.  ISTVT uses two:

  SpatialCLSToken  — one per frame, prepended to the patch sequence.
                     After the Spatial Transformer its output carries the
                     global spatial summary of that frame.

  TemporalCLSToken — one per sample, prepended to the frame sequence.
                     After the Temporal Transformer its output drives the
                     final classification head.

Shapes
------
  SpatialCLSToken
    Input  : (B, T,   N, C)   e.g. (B, 6, 361, 728)
    Output : (B, T, N+1, C)   e.g. (B, 6, 362, 728)

  TemporalCLSToken
    Input  : (B,   T, N, C)   e.g. (B, 6, 362, 728)
    Output : (B, T+1, N, C)   e.g. (B, 7, 362, 728)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class SpatialCLSToken(nn.Module):
    """
    Prepend a learnable spatial CLS token to the patch sequence of every frame.

    The same parameter is shared across all frames and all samples in a batch
    — the Spatial Transformer learns to specialise it per-frame through
    attention, without needing separate per-frame parameters.

    Parameter
    ---------
    cls_token : (1, 1, 1, embed_dim)  zero-initialised, expanded at runtime.

    Input  : (B, T,   N, C)
    Output : (B, T, N+1, C)
    """

    def __init__(self, embed_dim: int = 728) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        # (1, 1, 1, C) — broadcast over B and T
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, N, C)

        Returns
        -------
        Tensor  (B, T, N+1, C)  — CLS at position 0, patches at 1..N
        """
        B, T, N, C = x.shape

        assert C == self.embed_dim, (
            f"embed_dim mismatch: expected {self.embed_dim}, got {C}."
        )

        # Expand parameter -> (B, T, 1, C) and prepend
        cls = self.cls_token.expand(B, T, 1, C)
        out = torch.cat([cls, x], dim=2)  # (B, T, N+1, C)

        assert out.shape == (B, T, N + 1, C)
        return out

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}"


class TemporalCLSToken(nn.Module):
    """
    Prepend a learnable temporal CLS token along the temporal axis.

    The token occupies a full "virtual frame" slot — it has the same N spatial
    positions as every real frame so the Temporal Transformer can attend across
    all N spatial positions simultaneously when forming the global summary.

    Parameter
    ---------
    cls_token : (1, 1, num_patches, embed_dim)  zero-initialised.

    Input  : (B,   T, N, C)
    Output : (B, T+1, N, C)  — temporal CLS at temporal index 0
    """

    def __init__(self, num_patches: int = 362, embed_dim: int = 728) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.embed_dim   = embed_dim
        # (1, 1, N, C) — broadcast over B
        self.cls_token = nn.Parameter(torch.zeros(1, 1, num_patches, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, N, C)

        Returns
        -------
        Tensor  (B, T+1, N, C)  — temporal CLS at temporal index 0
        """
        B, T, N, C = x.shape

        assert N == self.num_patches, (
            f"num_patches mismatch: expected {self.num_patches}, got {N}."
        )
        assert C == self.embed_dim, (
            f"embed_dim mismatch: expected {self.embed_dim}, got {C}."
        )

        # Expand parameter -> (B, 1, N, C) and prepend along temporal dim
        cls = self.cls_token.expand(B, 1, N, C)
        out = torch.cat([cls, x], dim=1)  # (B, T+1, N, C)

        assert out.shape == (B, T + 1, N, C)
        return out

    def extra_repr(self) -> str:
        return f"num_patches={self.num_patches}, embed_dim={self.embed_dim}"
