"""
Smoke-test for the ISTVT Feature Extractor module.

Run from the project root:
    python test_feature_extractor.py

Checks
------
1. Module builds without errors.
2. Forward pass on a (2, 6, 3, 300, 300) input produces (2, 6, 728, 19, 19).
3. Single-frame path (B=1, T=1) also works.
4. Backbone freeze / unfreeze changes requires_grad correctly.
5. Parameter counts are printed.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.feature_extractor import FrameFeatureExtractor


def section(title: str) -> None:
    print(f"\n[{title}]")


def main() -> None:
    print("=" * 60)
    print("  ISTVT Feature Extractor — Smoke-test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice : {device}")

    # ── 1. Build model ────────────────────────────────────────────────────
    section("1. Model construction")
    model = FrameFeatureExtractor().to(device)
    model.eval()

    trainable, total = model.count_parameters()
    print(f"  Trainable params : {trainable:,}")
    print(f"  Total params     : {total:,}")

    # ── 2. Standard sequence forward pass ─────────────────────────────────
    section("2. Forward pass  (B=2, T=6, C=3, H=300, W=300)")
    B, T, C, H, W = 2, 6, 3, 300, 300
    x = torch.randn(B, T, C, H, W, device=device)

    print(f"  Input  shape : {tuple(x.shape)}")

    with torch.no_grad():
        out = model(x)

    print(f"  Output shape : {tuple(out.shape)}")

    expected = torch.Size([B, T, 728, 19, 19])
    assert out.shape == expected, (
        f"Expected {tuple(expected)}, got {tuple(out.shape)}"
    )
    print(f"  Shape check  : PASSED")

    # ── 3. Single-frame edge case ─────────────────────────────────────────
    section("3. Single-frame edge case  (B=1, T=1)")
    x_single = torch.randn(1, 1, C, H, W, device=device)

    with torch.no_grad():
        out_single = model(x_single)

    print(f"  Input  shape : {tuple(x_single.shape)}")
    print(f"  Output shape : {tuple(out_single.shape)}")
    assert out_single.shape == torch.Size([1, 1, 728, 19, 19])
    print(f"  Shape check  : PASSED")

    # ── 4. Freeze / unfreeze backbone ─────────────────────────────────────
    section("4. Freeze / unfreeze backbone")
    model.freeze_backbone()
    frozen = sum(1 for p in model.backbone.parameters() if not p.requires_grad)
    print(f"  Frozen params  : {frozen:,} (after freeze_backbone)")
    assert frozen > 0, "freeze_backbone did not freeze any parameters"

    model.unfreeze_backbone()
    unfrozen = sum(1 for p in model.backbone.parameters() if p.requires_grad)
    print(f"  Trainable params: {unfrozen:,} (after unfreeze_backbone)")
    assert unfrozen > 0, "unfreeze_backbone did not restore gradients"
    print(f"  Freeze test    : PASSED")

    # ── 5. Output dtype and range ─────────────────────────────────────────
    section("5. Output dtype and value range")
    print(f"  dtype  : {out.dtype}")
    print(f"  min    : {out.min().item():.4f}")
    print(f"  max    : {out.max().item():.4f}")
    print(f"  mean   : {out.mean().item():.4f}")
    assert out.dtype == torch.float32, "Output should be float32"
    print(f"  Dtype check    : PASSED")

    # ── Done ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  All checks passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
