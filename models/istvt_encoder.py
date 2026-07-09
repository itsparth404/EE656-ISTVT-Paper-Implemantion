"""
models/istvt_encoder.py

ISTVT Encoder — a stack of ISTVTBlock layers.

Each block applies:
  SelfSubtract -> TemporalAttention -> SpatialAttention -> FeedForward

Stacking depth=12 blocks gives the full ISTVT encoder used in the paper.

Input  : (B, 7, 362, 728)
Output : (B, 7, 362, 728)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.transformer_block import ISTVTBlock


class ISTVTEncoder(nn.Module):
    """
    Stack of ISTVT transformer blocks.

    Parameters
    ----------
    depth     : int    Number of blocks to stack.       Default 12.
    embed_dim : int    Token feature dimension.         Default 728.
    num_heads : int    Attention heads per block.       Default 8.
    mlp_ratio : int    FFN hidden dim multiplier.       Default 4.
    dropout   : float  Dropout for attention and FFN.  Default 0.0.
    debug     : bool   Print shape after every block.  Default False.
    """

    def __init__(
        self,
        depth:     int   = 12,
        embed_dim: int   = 728,
        num_heads: int   = 8,
        mlp_ratio: int   = 4,
        dropout:   float = 0.0,
        debug:     bool  = False,
    ) -> None:
        super().__init__()
        self.depth     = depth
        self.embed_dim = embed_dim
        self.debug     = debug

        self.blocks = nn.ModuleList([
            ISTVTBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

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

        for i, block in enumerate(self.blocks):
            x = block(x)
            if self.debug:
                print(f"  Block {i + 1:02d}/{self.depth} : {tuple(x.shape)}")

        assert x.shape == (B, T, N, C)
        return x

    def extra_repr(self) -> str:
        return (
            f"depth={self.depth}, "
            f"embed_dim={self.embed_dim}"
        )


# ── Self-contained test ───────────────────────────────────────────────────────

def _test() -> None:
    B, T, N, C = 2, 7, 362, 728

    SEP = "=" * 52

    # ── Default encoder (depth=12) ─────────────────────────────────────
    print(SEP)
    print("ISTVT Encoder — depth=12, debug=False")
    print(SEP)

    encoder = ISTVTEncoder(depth=12, embed_dim=C, num_heads=8, debug=False)
    encoder.eval()

    x = torch.randn(B, T, N, C)
    print(f"Input  : {tuple(x.shape)}")

    with torch.no_grad():
        out = encoder(x)

    print(f"Output : {tuple(out.shape)}")
    assert out.shape == (B, T, N, C), f"Shape mismatch: {out.shape}"
    print(SEP)

    # ── Debug mode (depth=3 for brevity) ──────────────────────────────
    print("ISTVT Encoder — depth=3, debug=True")
    print(SEP)

    encoder_dbg = ISTVTEncoder(depth=3, embed_dim=C, num_heads=8, debug=True)
    encoder_dbg.eval()

    x2 = torch.randn(B, T, N, C)
    print(f"Input  : {tuple(x2.shape)}")

    with torch.no_grad():
        out2 = encoder_dbg(x2)

    print(f"Output : {tuple(out2.shape)}")
    assert out2.shape == (B, T, N, C), f"Shape mismatch: {out2.shape}"
    print(SEP)

    # ── Parameter count ───────────────────────────────────────────────
    total = sum(p.numel() for p in encoder.parameters())
    print(f"Encoder depth=12 parameters : {total:,}")
    print(SEP)
    print("All assertions passed.")


if __name__ == "__main__":
    _test()
