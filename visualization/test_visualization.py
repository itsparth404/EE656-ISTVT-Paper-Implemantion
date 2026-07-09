"""
visualization/test_visualization.py

Smoke tests for the ISTVT visualization pipeline.

Creates a synthetic 6-frame sequence, runs the complete interpretability
pipeline on an untrained shallow model (depth=2 for speed), and verifies
all expected output files and tensor shapes are correct.

Usage
-----
    python -m visualization.test_visualization
    python -m visualization.test_visualization --quick   (skip gradient tests)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.istvt import ISTVT
from visualization.attention_rollout import AttentionRollout
from visualization.lrp import ClassifierHeadLRP
from visualization.deep_taylor import DeepTaylorDecomposer
from visualization.relevance_propagation import (
    ISTVTRelevancePropagator,
    _extract_encoder_output,
)
from visualization.spatial_heatmap import generate_spatial_heatmaps, save_spatial_heatmaps
from visualization.temporal_heatmap import save_temporal_heatmap
from visualization.visualization_utils import (
    apply_colormap,
    denormalize,
    load_frames_from_dir,
    normalize_heatmap,
    overlay_heatmap,
    upsample_map,
)

SEP = "=" * 60


def _synthetic_clip(B=1, T=6, C=3, H=300, W=300) -> torch.Tensor:
    """Random (B, T, C, H, W) tensor in ImageNet-normalised range."""
    return torch.randn(B, T, C, H, W)


def _synthetic_frames(T=6) -> list:
    return [(np.random.rand(300, 300, 3) * 255).astype(np.uint8) for _ in range(T)]


def _save_temp_frames(tmp_dir: Path, T=6) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i in range(T):
        arr = (np.random.rand(300, 300, 3) * 255).astype(np.uint8)
        Image.fromarray(arr).save(tmp_dir / f"frame_{i:04d}.png")


# ── Individual tests ──────────────────────────────────────────────────────────

def test_model_forward() -> None:
    print(f"\n{SEP}\nTEST: ISTVT forward pass\n{SEP}")
    model = ISTVT(depth=2)
    model.eval()
    with torch.no_grad():
        logit = model(_synthetic_clip())
    assert logit.shape == (1, 1), f"Got {logit.shape}"
    prob = torch.sigmoid(logit).item()
    assert 0 <= prob <= 1
    print(f"  logit={logit.item():.4f}  prob={prob:.4f}  PASSED")


def test_attention_weight_capture() -> None:
    print(f"\n{SEP}\nTEST: Attention weight capture\n{SEP}")
    model   = ISTVT(depth=2)
    rollout = AttentionRollout()
    rollout.enable(model)
    with torch.no_grad():
        model(_synthetic_clip())

    B, T, N, heads = 1, 7, 362, 8
    for i, block in enumerate(model.encoder.blocks):
        ws = block.spatial_attn.attention_weights
        wt = block.temporal_attn.attention_weights
        assert ws is not None, f"Block {i}: spatial weights None"
        assert wt is not None, f"Block {i}: temporal weights None"
        assert ws.shape == (B, T, heads, N, N), f"Block {i} spatial: {ws.shape}"
        assert wt.shape == (B, N, heads, T, T), f"Block {i} temporal: {wt.shape}"

    rollout.disable(model)
    for block in model.encoder.blocks:
        assert not block.spatial_attn.save_attn_weights
    print(f"  spatial: {ws.shape}  temporal: {wt.shape}  PASSED")


def test_attention_rollout() -> None:
    print(f"\n{SEP}\nTEST: Attention rollout\n{SEP}")
    model   = ISTVT(depth=2)
    rollout = AttentionRollout()
    rollout.enable(model)
    with torch.no_grad():
        model(_synthetic_clip())

    spatial  = rollout.get_spatial_heatmap(model, spatial_size=19)
    temporal = rollout.get_temporal_relevance(model)
    rollout.disable(model)

    assert spatial.shape  == (1, 6, 19, 19), f"spatial: {spatial.shape}"
    assert temporal.shape == (1, 6),          f"temporal: {temporal.shape}"
    assert (spatial  >= 0).all()
    assert (temporal >= 0).all()
    print(f"  spatial: {tuple(spatial.shape)}  temporal: {tuple(temporal.shape)}  PASSED")


def test_lrp() -> None:
    print(f"\n{SEP}\nTEST: LRP classifier head\n{SEP}")
    model   = ISTVT(depth=2)
    model.eval()
    clip    = _synthetic_clip()
    enc_out = _extract_encoder_output(model, clip, "cpu")
    lrp     = ClassifierHeadLRP()
    R_cls   = lrp.propagate(model.classifier, enc_out)
    assert R_cls.shape == (1, 728), f"Got {R_cls.shape}"
    print(f"  R_cls: {tuple(R_cls.shape)}  sum={R_cls.sum().item():.4f}  PASSED")


def test_deep_taylor() -> None:
    print(f"\n{SEP}\nTEST: Deep Taylor Decomposition\n{SEP}")
    model   = ISTVT(depth=2)
    model.eval()
    clip    = _synthetic_clip()
    enc_out = _extract_encoder_output(model, clip, "cpu")
    dtd     = DeepTaylorDecomposer()
    R_eps   = dtd.decompose(model.classifier, enc_out)
    R_w2    = dtd.decompose(model.classifier, enc_out, use_w2_rule=True)
    assert R_eps.shape == (1, 728)
    assert R_w2.shape  == (1, 728)
    print(f"  eps-rule: {tuple(R_eps.shape)}  w2-rule: {tuple(R_w2.shape)}  PASSED")


def test_rollout_propagator() -> None:
    print(f"\n{SEP}\nTEST: ISTVTRelevancePropagator (rollout)\n{SEP}")
    model = ISTVT(depth=2)
    prop  = ISTVTRelevancePropagator()
    res   = prop.compute_rollout(model, _synthetic_clip())
    assert res["spatial_rollout"].shape    == (1, 6, 19, 19)
    assert res["temporal_relevance"].shape == (1, 6)
    assert isinstance(res["prob"], float)
    print(f"  spatial: {tuple(res['spatial_rollout'].shape)}  "
          f"temporal: {tuple(res['temporal_relevance'].shape)}  PASSED")


def test_gradient_input() -> None:
    print(f"\n{SEP}\nTEST: Gradient × Input\n{SEP}")
    model = ISTVT(depth=2)
    prop  = ISTVTRelevancePropagator()
    res   = prop.compute_gradient_input(model, _synthetic_clip())
    assert res["gradient_input"].shape == (1, 6, 300, 300)
    assert (res["gradient_input"] >= 0).all()
    print(f"  shape: {tuple(res['gradient_input'].shape)}  PASSED")


def test_compute_all() -> None:
    print(f"\n{SEP}\nTEST: Full combined pipeline\n{SEP}")
    model = ISTVT(depth=2)
    prop  = ISTVTRelevancePropagator()
    res   = prop.compute_all(model, _synthetic_clip())
    assert res["combined"].shape        == (1, 6, 300, 300)
    assert res["spatial_rollout"].shape == (1, 6, 19, 19)
    assert res["label"] in ("FAKE", "REAL")
    print(f"  combined: {tuple(res['combined'].shape)}  label={res['label']}  PASSED")


def test_spatial_heatmaps(tmp_dir: Path) -> None:
    print(f"\n{SEP}\nTEST: Spatial heatmap save\n{SEP}")
    frames    = _synthetic_frames()
    relevance = torch.rand(1, 6, 19, 19)
    overlays  = generate_spatial_heatmaps(relevance, frames)
    assert len(overlays) == 6
    for ov in overlays:
        assert ov.shape == (300, 300, 3) and ov.dtype == np.uint8

    paths = save_spatial_heatmaps(overlays, out_dir=tmp_dir / "spatial")
    for p in paths[:6]:
        assert p.exists(), f"Missing: {p}"
    print(f"  {len(overlays)} overlays  {len(paths)} files saved  PASSED")


def test_temporal_heatmap(tmp_dir: Path) -> None:
    print(f"\n{SEP}\nTEST: Temporal heatmap save\n{SEP}")
    path = save_temporal_heatmap(
        torch.rand(6), prediction_prob=0.87, label="FAKE",
        out_dir=tmp_dir / "temporal",
    )
    assert path.exists()
    print(f"  Saved: {path}  PASSED")


def test_frame_loader(tmp_dir: Path) -> None:
    print(f"\n{SEP}\nTEST: Frame loader\n{SEP}")
    frame_dir = tmp_dir / "frames"
    _save_temp_frames(frame_dir, T=6)
    clip, frames = load_frames_from_dir(frame_dir, num_frames=6)
    assert clip.shape == (1, 6, 3, 300, 300)
    assert len(frames) == 6
    assert frames[0].shape == (300, 300, 3)
    print(f"  clip: {tuple(clip.shape)}  frames: {len(frames)}  PASSED")


def test_upsample_map() -> None:
    print(f"\n{SEP}\nTEST: upsample_map\n{SEP}")
    x  = torch.rand(1, 6, 19, 19)
    up = upsample_map(x, (300, 300))
    assert up.shape == (1, 6, 300, 300)
    print(f"  19x19 -> 300x300: {tuple(up.shape)}  PASSED")


# ── Runner ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Skip gradient-based tests")
    args = parser.parse_args()

    print(SEP)
    print("ISTVT Visualization Pipeline — Smoke Tests")
    print(f"PyTorch : {torch.__version__}")
    print(f"Device  : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(SEP)

    no_tmp_tests = [
        test_model_forward,
        test_attention_weight_capture,
        test_attention_rollout,
        test_lrp,
        test_deep_taylor,
        test_rollout_propagator,
        test_upsample_map,
    ]
    if not args.quick:
        no_tmp_tests += [test_gradient_input, test_compute_all]

    passed = failed = 0
    for fn in no_tmp_tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"\n  FAILED — {fn.__name__}: {exc}")
            import traceback; traceback.print_exc()
            failed += 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for fn in [test_spatial_heatmaps, test_temporal_heatmap, test_frame_loader]:
            try:
                fn(tmp_dir)
                passed += 1
            except Exception as exc:
                print(f"\n  FAILED — {fn.__name__}: {exc}")
                import traceback; traceback.print_exc()
                failed += 1

    print(f"\n{SEP}")
    print(f"Results: {passed} passed, {failed} failed")
    print(SEP)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
