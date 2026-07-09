"""
models/temporal_attention.py

Temporal Self-Attention for ISTVT.

Motivation
----------
Deepfake artefacts are often temporally inconsistent — a patch that looks
authentic in one frame may exhibit blending or frequency artefacts in the
next.  Temporal attention gives the model a direct mechanism to compare the
same patch location across all T frames simultaneously, capturing these
inconsistencies without any explicit hand-crafted difference computation.

Attention axis
--------------
  For each of the N spatial patch positions (including the spatial CLS),
  the T temporal tokens (including the temporal CLS) attend to each other.

  This is achieved by transposing the tensor so that the temporal dimension
  is the sequence axis and the spatial dimension is folded into the batch:

    (B, T, N, C)
      -> permute(0, 2, 1, 3)  -> (B, N, T, C)
      -> reshape(B*N, T, C)   -> MultiheadAttention
      -> reshape(B, N, T, C)
      -> permute(0, 2, 1, 3)  -> (B, T, N, C)

Architecture
------------
  Pre-LayerNorm transformer block (more stable training than post-LN):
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


class TemporalAttention(nn.Module):
    """
    Multi-head self-attention across the temporal dimension.

    For every spatial position the T temporal tokens form a sequence that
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
        # Shape: (B, N, num_heads, T, T)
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

        # ── Reshape: treat each spatial position as an independent sequence ──
        # (B, T, N, C) -> (B, N, T, C) -> (B*N, T, C)
        x_t      = x.permute(0, 2, 1, 3).contiguous().reshape(B * N, T, C)
        x_t_norm = self.norm(x_t)

        if self.save_attn_weights:
            # average_attn_weights=False → per-head weights: (B*N, num_heads, T, T)
            attn_out, attn_w = self.attn(
                x_t_norm, x_t_norm, x_t_norm,
                need_weights=True,
                average_attn_weights=False,
            )
            w = attn_w.reshape(B, N, self.num_heads, T, T)
            self.attention_weights = w.detach() if self.detach_weights else w
        else:
            attn_out, _ = self.attn(x_t_norm, x_t_norm, x_t_norm)

        # ── Pre-LN + residual ─────────────────────────────────────────────────
        x_t = x_t + attn_out

        # ── Restore original layout ───────────────────────────────────────────
        # (B*N, T, C) -> (B, N, T, C) -> (B, T, N, C)
        out = x_t.reshape(B, N, T, C).permute(0, 2, 1, 3).contiguous()

        assert out.shape == (B, T, N, C)
        return out

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, num_heads={self.num_heads}"
