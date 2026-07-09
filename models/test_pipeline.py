"""
models/test_pipeline.py

End-to-end shape test for the ISTVT token preparation pipeline.

Passes a synthetic feature map through every stage and prints the tensor
shape at each step, then verifies the final shape with hard assertions.

Expected output
---------------
  Feature Maps         : (2, 6, 728, 19, 19)
  Tokenizer            : (2, 6, 361, 728)
  Spatial CLS          : (2, 6, 362, 728)
  Temporal CLS         : (2, 7, 362, 728)
  Positional Embedding : (2, 7, 362, 728)
  SelfSubtract         : (2, 7, 362, 728)
  Temporal Attention   : (2, 7, 362, 728)
  Spatial Attention    : (2, 7, 362, 728)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on the path when run directly as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from models.tokenizer            import Tokenizer
from models.cls_tokens           import SpatialCLSToken, TemporalCLSToken
from models.positional_embedding import PositionalEmbedding
from models.self_subtract        import SelfSubtract
from models.temporal_attention   import TemporalAttention
from models.spatial_attention    import SpatialAttention


# ── Constants ─────────────────────────────────────────────────────────────────
B        = 2    # batch size
T        = 6    # frames per sample
C        = 728  # feature channels (Xception Entry Flow output)
H = W    = 19   # spatial grid size
N        = H * W               # 361 patches
N_S      = N + 1               # 362  (+ spatial CLS)
T_TOTAL  = T + 1               # 7    (+ temporal CLS)


# ── Build pipeline ────────────────────────────────────────────────────────────

def build_pipeline() -> tuple:
    tokenizer    = Tokenizer(spatial_size=H, embed_dim=C)
    spatial_cls  = SpatialCLSToken(embed_dim=C)
    temporal_cls = TemporalCLSToken(num_patches=N_S, embed_dim=C)
    pos_embed    = PositionalEmbedding(num_frames=T_TOTAL, num_tokens=N_S, embed_dim=C)
    self_sub     = SelfSubtract()
    temp_attn    = TemporalAttention(embed_dim=C, num_heads=8)
    spat_attn    = SpatialAttention(embed_dim=C, num_heads=8)

    return tokenizer, spatial_cls, temporal_cls, pos_embed, self_sub, temp_attn, spat_attn


# ── Test ──────────────────────────────────────────────────────────────────────

def run_pipeline() -> None:
    tokenizer, spatial_cls, temporal_cls, pos_embed, self_sub, temp_attn, spat_attn = (
        build_pipeline()
    )

    # Eval mode — disables dropout during the shape test
    for m in (tokenizer, spatial_cls, temporal_cls, pos_embed, self_sub, temp_attn, spat_attn):
        m.eval()

    SEP = "=" * 52

    with torch.no_grad():

        # Input: synthetic feature maps from the Xception Entry Flow
        x = torch.randn(B, T, C, H, W)
        print(SEP)
        print("ISTVT Token Preparation Pipeline")
        print(SEP)
        print(f"Feature Maps         : {tuple(x.shape)}")

        # Step 1 — Tokenization
        x = tokenizer(x)
        assert x.shape == (B, T, N, C), f"Tokenizer: {tuple(x.shape)}"
        print(f"Tokenizer            : {tuple(x.shape)}")

        # Step 2 — Spatial CLS token
        x = spatial_cls(x)
        assert x.shape == (B, T, N_S, C), f"SpatialCLS: {tuple(x.shape)}"
        print(f"Spatial CLS          : {tuple(x.shape)}")

        # Step 3 — Temporal CLS token
        x = temporal_cls(x)
        assert x.shape == (B, T_TOTAL, N_S, C), f"TemporalCLS: {tuple(x.shape)}"
        print(f"Temporal CLS         : {tuple(x.shape)}")

        # Step 4 — Positional embedding
        x = pos_embed(x)
        assert x.shape == (B, T_TOTAL, N_S, C), f"PosEmbed: {tuple(x.shape)}"
        print(f"Positional Embedding : {tuple(x.shape)}")

        # Step 5 — Self-subtract
        x = self_sub(x)
        assert x.shape == (B, T_TOTAL, N_S, C), f"SelfSubtract: {tuple(x.shape)}"
        print(f"SelfSubtract         : {tuple(x.shape)}")

        # Step 6 — Temporal attention
        x = temp_attn(x)
        assert x.shape == (B, T_TOTAL, N_S, C), f"TemporalAttn: {tuple(x.shape)}"
        print(f"Temporal Attention   : {tuple(x.shape)}")

        # Step 7 — Spatial attention
        x = spat_attn(x)
        assert x.shape == (B, T_TOTAL, N_S, C), f"SpatialAttn: {tuple(x.shape)}"
        print(f"Spatial Attention    : {tuple(x.shape)}")

    print(SEP)
    print("All shape assertions passed.")
    print(SEP)


if __name__ == "__main__":
    run_pipeline()
