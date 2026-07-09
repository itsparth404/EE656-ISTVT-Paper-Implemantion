"""
models/transformer_block.py

ISTVT Transformer Block.

One complete processing unit of the ISTVT encoder.  Stacking N of these
blocks gives the full encoder depth.

Pipeline inside the block
-------------------------

  x  (B, 7, 362, 728)
  |
  SelfSubtract          -- inter-frame residuals (no skip; intentional signal)
  |
  TemporalAttention     -- Pre-LN + MHA across frames per patch  + residual
  |
  SpatialAttention      -- Pre-LN + MHA across patches per frame + residual
  |
  LayerNorm
  |
  FeedForward           -- Linear(728->2912) + GELU + Dropout + Linear(2912->728)
  |  (residual add)
  |
  x  (B, 7, 362, 728)

LayerNorm placement
-------------------
  The two attention sub-layers own their Pre-LN + residual internally.
  The FFN sub-layer follows the same Pre-LN convention, implemented here:

      x = x + FFN( LN(x) )

  This is the Pre-LN (post-2019) formulation used by most modern ViT variants
  (e.g. DeiT, Swin) and is more training-stable than the original post-LN.

Input  : (B, 7, 362, 728)
Output : (B, 7, 362, 728)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.self_subtract      import SelfSubtract
from models.temporal_attention import TemporalAttention
from models.spatial_attention  import SpatialAttention
from models.feed_forward       import FeedForward


class ISTVTBlock(nn.Module):
    """
    One ISTVT encoder block.

    Parameters
    ----------
    embed_dim  : int    Token feature dimension.       Default 728.
    num_heads  : int    Attention heads.               Default 8.
    mlp_ratio  : int    FFN hidden dim multiplier.     Default 4  (-> 2912).
    dropout    : float  Dropout for attention + FFN.   Default 0.0.
    """

    def __init__(
        self,
        embed_dim: int   = 728,
        num_heads: int   = 8,
        mlp_ratio: int   = 4,
        dropout:   float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        self.self_subtract  = SelfSubtract()
        self.temporal_attn  = TemporalAttention(embed_dim, num_heads, dropout)
        self.spatial_attn   = SpatialAttention(embed_dim, num_heads, dropout)
        self.norm_ffn       = nn.LayerNorm(embed_dim)
        self.ffn            = FeedForward(embed_dim, mlp_ratio, dropout)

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

        # 1 — Inter-frame difference (no residual: the difference IS the signal)
        x = self.self_subtract(x)                   # (B, T, N, C)

        # 2 — Temporal attention  [Pre-LN + residual inside the module]
        x = self.temporal_attn(x)                   # (B, T, N, C)

        # 3 — Spatial attention   [Pre-LN + residual inside the module]
        x = self.spatial_attn(x)                    # (B, T, N, C)

        # 4 — Feed-forward: Pre-LN + residual at block level
        x = x + self.ffn(self.norm_ffn(x))          # (B, T, N, C)

        assert x.shape == (B, T, N, C)
        return x

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, "
            f"num_heads={self.temporal_attn.num_heads}, "
            f"hidden_dim={self.ffn.hidden_dim}"
        )


# ── Self-contained test ───────────────────────────────────────────────────────

def _test() -> None:
    B, T, N, C = 2, 7, 362, 728

    block = ISTVTBlock(embed_dim=C, num_heads=8, mlp_ratio=4, dropout=0.0)
    block.eval()

    x = torch.randn(B, T, N, C)

    SEP = "=" * 52
    print(SEP)
    print("ISTVT Transformer Block — shape trace")
    print(SEP)
    print(f"Input               : {tuple(x.shape)}")

    with torch.no_grad():
        # Step-by-step trace
        x1 = block.self_subtract(x)
        print(f"SelfSubtract        : {tuple(x1.shape)}")

        x2 = block.temporal_attn(x1)
        print(f"Temporal Attention  : {tuple(x2.shape)}")

        x3 = block.spatial_attn(x2)
        print(f"Spatial Attention   : {tuple(x3.shape)}")

        x4 = x3 + block.ffn(block.norm_ffn(x3))
        print(f"Feed Forward        : {tuple(x4.shape)}")

    print(SEP)

    # Full block on a fresh input
    with torch.no_grad():
        out = block(torch.randn(B, T, N, C))

    print(f"ISTVTBlock output   : {tuple(out.shape)}")
    print(SEP)
    print(f"Block architecture  :\n{block}")
    print(SEP)

    # Assertions
    assert x1.shape == (B, T, N, C), f"SelfSubtract: {x1.shape}"
    assert x2.shape == (B, T, N, C), f"TemporalAttn: {x2.shape}"
    assert x3.shape == (B, T, N, C), f"SpatialAttn:  {x3.shape}"
    assert x4.shape == (B, T, N, C), f"FFN:          {x4.shape}"
    assert out.shape == (B, T, N, C), f"ISTVTBlock:   {out.shape}"

    print("All assertions passed.")


if __name__ == "__main__":
    _test()
