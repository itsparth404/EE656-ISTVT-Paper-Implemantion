"""
models/spatial_attention.py

Spatial Self-Attention for ISTVT.

Motivation
----------
Within a single face frame, deepfake artefacts rarely affect only one patch
in isolation — blending boundaries, unnatural skin texture, and lighting
discontinuities span multiple adjacent regions.  Spatial attention lets each
patch query all other patches within its frame, building a globally-aware
representation of intra-frame inconsistency.

Attention axis
--------------
  For each of the T temporal positions (including the temporal CLS) the N
  spatial tokens (including the spatial CLS) attend to each other.

  This is achieved by folding the temporal dimension into the batch so that
  the spatial dimension is the sequence axis:

    (B, T, N, C) -> reshape(B*T, N, C) -> MultiheadAttention
                 -> reshape(B, T, N, C)

Architecture
------------
  Pre-LayerNorm transformer block:
    out = x + MHA( LN(x) )

Input  : (B, T, N, C)  e.g. (B, 7, 362, 728)
Output : (B, T, N, C)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class SpatialAttention(nn.Module):
    """
    Multi-head self-attention across the spatial (patch) dimension.

    For every temporal position the N spatial tokens form a sequence that
    is processed by shared MHA weights.

    Parameters
    ----------
    embed_dim : int   Feature dimension C.         Default 728.
    num_heads : int   Number of attention heads.   Default 8.
    dropout   : float Attention dropout rate.      Default 0.0.
    """

    def __init__(
        self,
        embed_dim: int   = 728,
        num_heads: int   = 8,
        dropout:   float = 0.0,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}."
        )
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,  # expects (batch, seq, embed)
        )

        # ── XAI flags (both False by default — zero training overhead) ────────
        self.save_attn_weights: bool = False
        # True  → stored tensor detached (pure rollout, memory-efficient)
        # False → stored tensor in graph (gradient-weighted rollout, Chefer 2021)
        self.detach_weights: bool = True
        # Populated after each forward when save_attn_weights=True.
        # Shape: (B, T, num_heads, N, N)
        self.attention_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, N, C)

        Returns
        -------
        Tensor  (B, T, N, C)
        """
        B, T, N, C = x.shape

        assert C == self.embed_dim, (
            f"embed_dim mismatch: expected {self.embed_dim}, got {C}."
        )

        # ── Reshape: treat each temporal position as an independent sequence ──
        # (B, T, N, C) -> (B*T, N, C)
        x_s      = x.reshape(B * T, N, C)
        x_s_norm = self.norm(x_s)

        if self.save_attn_weights:
            # average_attn_weights=False → per-head weights: (B*T, num_heads, N, N)
            attn_out, attn_w = self.attn(
                x_s_norm, x_s_norm, x_s_norm,
                need_weights=True,
                average_attn_weights=False,
            )
            w = attn_w.reshape(B, T, self.num_heads, N, N)
            self.attention_weights = w.detach() if self.detach_weights else w
        else:
            attn_out, _ = self.attn(x_s_norm, x_s_norm, x_s_norm)

        # ── Pre-LN + residual ─────────────────────────────────────────────────
        x_s = x_s + attn_out

        # ── Restore original layout ───────────────────────────────────────────
        # (B*T, N, C) -> (B, T, N, C)
        out = x_s.reshape(B, T, N, C)

        assert out.shape == (B, T, N, C)
        return out

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, num_heads={self.num_heads}"
