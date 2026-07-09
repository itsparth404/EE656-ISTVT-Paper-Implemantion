"""
models/tokenizer.py

Patch tokenization — (B, T, C, H, W) -> (B, T, N, C).

Responsibility: flatten the spatial grid from the Xception Entry Flow into a
flat sequence of patch vectors.  No CLS tokens, no positional information —
those are injected by downstream modules (cls_tokens.py, positional_embedding.py).

Input  : (B, T, C, H, W)  e.g. (B, 6, 728, 19, 19)
Output : (B, T, N, C)     e.g. (B, 6, 361, 728)   where N = H * W = 361
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class Tokenizer(nn.Module):
    """
    Convert per-frame feature maps into sequences of patch tokens.

    No learnable parameters — purely reshape + permute.
    Every 1×1 spatial location in the (H, W) grid becomes one token
    whose feature vector is the C-dimensional channel slice at that site.

    Parameters
    ----------
    spatial_size : int   H = W of incoming feature maps.  Default 19.
    embed_dim    : int   Channel depth C.                  Default 728.
    """

    def __init__(self, spatial_size: int = 19, embed_dim: int = 728) -> None:
        super().__init__()
        self.spatial_size = spatial_size
        self.embed_dim    = embed_dim
        self.num_patches  = spatial_size * spatial_size  # 361

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, C, H, W)

        Returns
        -------
        Tensor  (B, T, N, C)  where N = H * W
        """
        B, T, C, H, W = x.shape

        assert H == self.spatial_size and W == self.spatial_size, (
            f"Expected spatial {self.spatial_size}x{self.spatial_size}, got {H}x{W}."
        )
        assert C == self.embed_dim, (
            f"Expected embed_dim={self.embed_dim}, got C={C}."
        )

        # (B, T, C, H, W) -> flatten H,W -> (B, T, C, N) -> (B, T, N, C)
        tokens = x.flatten(start_dim=3).permute(0, 1, 3, 2).contiguous()

        assert tokens.shape == (B, T, self.num_patches, self.embed_dim), (
            f"Output shape mismatch: {tuple(tokens.shape)}"
        )
        return tokens

    def extra_repr(self) -> str:
        return (
            f"spatial_size={self.spatial_size}, "
            f"embed_dim={self.embed_dim}, "
            f"num_patches={self.num_patches}"
        )
