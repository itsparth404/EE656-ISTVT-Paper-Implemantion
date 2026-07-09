"""
models/positional_embedding.py

Learnable 2-D positional embeddings for the full ISTVT token tensor.

After both CLS tokens have been inserted the tensor has shape
(B, T+1, N+1, C) = (B, 7, 362, 728).  A single (1, 7, 362, 728) parameter
is added element-wise so the transformer can distinguish:

  - which temporal position (frame index or temporal CLS)
  - which spatial position (patch index or spatial CLS)

Why learnable rather than sinusoidal?
--------------------------------------
  The spatial layout after face-cropping does not follow a universal
  frequency pattern, and the temporal order of 6 frames is short enough
  that a fully learned table (7 * 362 = 2534 entries) converges easily.
  ViT (Dosovitskiy 2021) reports the same or better results with learnable
  over fixed sinusoidal embeddings.

Input  : (B, T, N, C)  — tokens after both CLS insertions
Output : (B, T, N, C)  — same shape, positional info added
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class PositionalEmbedding(nn.Module):
    """
    Learnable positional embedding table added directly to the token tensor.

    Parameters
    ----------
    num_frames  : int   Full temporal length including temporal CLS (T+1 = 7).
    num_tokens  : int   Full spatial length including spatial CLS (N+1 = 362).
    embed_dim   : int   Channel depth C (= 728).
    """

    def __init__(
        self,
        num_frames: int = 7,
        num_tokens: int = 362,
        embed_dim:  int = 728,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.num_tokens = num_tokens
        self.embed_dim  = embed_dim

        # (1, T, N, C) — broadcast over batch
        self.embedding = nn.Parameter(torch.zeros(1, num_frames, num_tokens, embed_dim))
        # Truncated normal init (ViT convention) — avoids dead regions at start
        nn.init.trunc_normal_(self.embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, N, C)

        Returns
        -------
        Tensor  (B, T, N, C)  — x + positional embedding, broadcast over B
        """
        B, T, N, C = x.shape

        assert T == self.num_frames, (
            f"num_frames mismatch: expected {self.num_frames}, got {T}."
        )
        assert N == self.num_tokens, (
            f"num_tokens mismatch: expected {self.num_tokens}, got {N}."
        )
        assert C == self.embed_dim, (
            f"embed_dim mismatch: expected {self.embed_dim}, got {C}."
        )

        return x + self.embedding  # broadcast: (1, T, N, C) + (B, T, N, C)

    def extra_repr(self) -> str:
        return (
            f"num_frames={self.num_frames}, "
            f"num_tokens={self.num_tokens}, "
            f"embed_dim={self.embed_dim}"
        )
