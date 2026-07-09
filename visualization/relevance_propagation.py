"""
visualization/relevance_propagation.py

Full relevance propagation pipeline for ISTVT.

Three complementary attribution methods
----------------------------------------
Method 1 — Attention Rollout (Abnar & Zuidema 2020)
    Traces information flow through attention weights across all 12 blocks.
    Produces spatial maps (19×19 per frame) and temporal relevance.
    Memory-efficient: no gradient computation required.

Method 2 — Gradient × Input
    Standard attribution: R = |∇_x score ⊙ x|.
    Pixel-level detail; requires one backward pass.

Method 3 — Gradient-weighted Rollout (Chefer et al. 2021)
    Weights each layer's attention by d(score)/d(attention) before rollout.
    More faithful; requires gradient computation.
    Reference: "Transformer Interpretability Beyond Attention Visualization."

Combined heatmap
----------------
    combined = normalize(rollout_upsampled) × normalize(gradient_input)
Preserves transformer spatial structure while adding pixel-level detail.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visualization.attention_rollout import AttentionRollout
from visualization.lrp import ClassifierHeadLRP
from visualization.deep_taylor import DeepTaylorDecomposer
from visualization.visualization_utils import upsample_map


def _normalize(t: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalise tensor to [0, 1]."""
    B    = t.shape[0]
    flat = t.reshape(B, -1)
    vmin = flat.min(dim=-1).values.reshape(B, *([1] * (t.dim() - 1)))
    vmax = flat.max(dim=-1).values.reshape(B, *([1] * (t.dim() - 1)))
    return (t - vmin) / (vmax - vmin + eps)


def _extract_encoder_output(model, clip: torch.Tensor, device: str) -> torch.Tensor:
    """Capture encoder output via a forward hook on the classifier."""
    captured: List[torch.Tensor] = []

    def hook(module, inputs, output):
        captured.append(inputs[0].detach())

    handle = model.classifier.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(clip.to(device))
    finally:
        handle.remove()

    return captured[0] if captured else None


def _rollout_grad_cams(
    cams:          List[torch.Tensor],
    discard_ratio: float = 0.0,
) -> torch.Tensor:
    """
    Apply rollout to head-averaged gradient-CAM tensors of shape (B, T, N, N).

    Different from AttentionRollout._rollout() which takes (B, X, heads, S, S).
    """
    if not cams:
        raise ValueError("Empty cam list.")

    B, T, N, _ = cams[0].shape
    eye     = torch.eye(N, device=cams[0].device)
    rollout = eye.unsqueeze(0).unsqueeze(0).expand(B, T, N, N).clone()

    for cam in cams:
        cam = cam + eye.unsqueeze(0).unsqueeze(0)
        cam = cam / cam.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        rollout = torch.bmm(
            cam.reshape(B * T, N, N),
            rollout.reshape(B * T, N, N),
        ).reshape(B, T, N, N)

    return rollout


class ISTVTRelevancePropagator:
    """
    Unified relevance propagation for ISTVT.

    Parameters
    ----------
    discard_ratio : float  Fraction of lowest attention weights to zero (noise suppression).
    image_size    : tuple  Target heatmap resolution. Default (300, 300).
    spatial_size  : int    Feature map grid size (H=W). Default 19.
    """

    def __init__(
        self,
        discard_ratio: float = 0.0,
        image_size:    tuple = (300, 300),
        spatial_size:  int   = 19,
    ) -> None:
        self.discard_ratio = discard_ratio
        self.image_size    = image_size
        self.spatial_size  = spatial_size
        self._rollout      = AttentionRollout(discard_ratio=discard_ratio)
        self._lrp          = ClassifierHeadLRP()
        self._dtd          = DeepTaylorDecomposer()

    # ── Method 1: Pure attention rollout ─────────────────────────────────────

    def compute_rollout(
        self, model, clip: torch.Tensor, device: str = "cpu"
    ) -> Dict:
        """
        Attention rollout (no gradients needed).

        Returns
        -------
        dict:
            spatial_rollout    : (1, 6, 19, 19)
            temporal_relevance : (1, 6)
            prob               : float
        """
        model.eval()
        clip = clip.to(device)
        self._rollout.enable(model)

        with torch.no_grad():
            logit = model(clip)
            prob  = torch.sigmoid(logit).item()

        spatial  = self._rollout.get_spatial_heatmap(model, self.spatial_size).cpu()
        temporal = self._rollout.get_temporal_relevance(model).cpu()
        self._rollout.disable(model)

        return {
            "spatial_rollout":    spatial,
            "temporal_relevance": temporal,
            "prob":               prob,
        }

    # ── Method 2: Gradient × Input ────────────────────────────────────────────

    def compute_gradient_input(
        self, model, clip: torch.Tensor, device: str = "cpu"
    ) -> Dict:
        """
        Gradient × Input pixel-level attribution.

        Returns
        -------
        dict:
            gradient_input : (1, 6, H, W) — per-pixel relevance (non-negative)
            prob           : float
        """
        model.eval()
        clip = clip.to(device).float()
        x    = clip.requires_grad_(True)

        with torch.enable_grad():
            logit = model(x)
            prob  = torch.sigmoid(logit).squeeze()
            prob.backward()

        grad      = x.grad.detach()                    # (1, 6, 3, H, W)
        relevance = (grad * clip.detach()).abs()        # element-wise product
        relevance = relevance.sum(dim=2)               # (1, 6, H, W)

        return {
            "gradient_input": relevance.cpu(),
            "prob":           float(prob.item()),
        }

    # ── Method 3: Gradient-weighted attention rollout (Chefer 2021) ───────────

    def compute_gradient_rollout(
        self, model, clip: torch.Tensor, device: str = "cpu"
    ) -> Dict:
        """
        Gradient-weighted attention rollout (Chefer et al. 2021).

        cam_l = clamp(A_l ⊙ grad_A_l, min=0).mean(heads)

        Returns
        -------
        dict:
            spatial_grad_rollout : (1, 6, 19, 19)
            prob                 : float
        """
        model.eval()
        clip = clip.to(device).float()

        for block in model.encoder.blocks:
            block.spatial_attn.save_attn_weights  = True
            block.spatial_attn.detach_weights     = False
            block.temporal_attn.save_attn_weights = True
            block.temporal_attn.detach_weights    = False

        try:
            with torch.enable_grad():
                logit = model(clip)
                prob  = torch.sigmoid(logit).squeeze()

                for block in model.encoder.blocks:
                    if block.spatial_attn.attention_weights is not None:
                        block.spatial_attn.attention_weights.retain_grad()

                prob.backward()

            grad_cams: List[torch.Tensor] = []
            for block in model.encoder.blocks:
                A = block.spatial_attn.attention_weights
                G = block.spatial_attn.attention_weights.grad if A is not None else None
                if A is not None and G is not None:
                    cam = (A * G).clamp(min=0).mean(dim=2)   # (B, T, N, N)
                    grad_cams.append(cam.detach().cpu())

            if grad_cams:
                rollout    = _rollout_grad_cams(grad_cams, self.discard_ratio)
                cls_row    = rollout[:, :, 0, :]    # (B, T=7, N=362)
                patch_attn = cls_row[:, 1:, 1:]     # (B, 6, 361)
                B          = patch_attn.shape[0]
                spatial_map = patch_attn.reshape(B, 6, self.spatial_size, self.spatial_size)
            else:
                # fallback to pure rollout
                self._rollout.enable(model)
                with torch.no_grad():
                    model(clip)
                spatial_map = self._rollout.get_spatial_heatmap(model, self.spatial_size)
                self._rollout.disable(model)

        finally:
            for block in model.encoder.blocks:
                block.spatial_attn.save_attn_weights  = False
                block.spatial_attn.detach_weights     = True
                block.temporal_attn.save_attn_weights = False
                block.temporal_attn.detach_weights    = True
                block.spatial_attn.attention_weights  = None
                block.temporal_attn.attention_weights = None

        return {
            "spatial_grad_rollout": spatial_map.cpu(),
            "prob":                 float(prob.item()),
        }

    # ── LRP through classifier head ────────────────────────────────────────────

    def compute_lrp(
        self, model, clip: torch.Tensor, device: str = "cpu"
    ) -> Dict:
        """
        LRP through classifier head + attention rollout through encoder.

        Returns
        -------
        dict:
            lrp_spatial   : (1, 6, 19, 19)
            lrp_temporal  : (1, 6)
            cls_relevance : (1, 728)
            prob          : float
        """
        model.eval()
        clip = clip.to(device)
        self._rollout.enable(model)

        with torch.no_grad():
            logit       = model(clip)
            prob        = torch.sigmoid(logit)
            encoder_out = _extract_encoder_output(model, clip, device)

        R_cls    = self._lrp.propagate(model.classifier, encoder_out)
        spatial  = self._rollout.get_spatial_heatmap(model, self.spatial_size).cpu()
        temporal = self._rollout.get_temporal_relevance(model).cpu()
        self._rollout.disable(model)

        # Weight rollout by CLS relevance magnitude
        magnitude = R_cls.abs().mean(dim=-1)               # (B,)
        spatial   = spatial  * magnitude.view(-1, 1, 1, 1)
        temporal  = temporal * magnitude.view(-1, 1)

        return {
            "lrp_spatial":   spatial.cpu(),
            "lrp_temporal":  temporal.cpu(),
            "cls_relevance": R_cls.detach().cpu(),
            "prob":          float(prob.item()),
        }

    # ── Combined pipeline ──────────────────────────────────────────────────────

    def compute_all(
        self, model, clip: torch.Tensor, device: str = "cpu"
    ) -> Dict:
        """
        Run rollout + gradient-input and fuse into a combined heatmap.

        Combined: normalize(rollout_upsampled) × normalize(gradient_input)

        Returns
        -------
        dict:
            spatial_rollout    : (1, 6, 19, 19)
            temporal_relevance : (1, 6)
            gradient_input     : (1, 6, H, W)
            combined           : (1, 6, H, W)  — fused pixel-level heatmap
            prob               : float
            label              : str
        """
        H, W = clip.shape[-2:]

        rollout_out = self.compute_rollout(model, clip, device)
        spatial_r   = rollout_out["spatial_rollout"]
        temporal_r  = rollout_out["temporal_relevance"]
        prob        = rollout_out["prob"]

        grad_out   = self.compute_gradient_input(model, clip, device)
        grad_input = grad_out["gradient_input"]

        # Upsample rollout to pixel resolution
        spatial_up   = upsample_map(spatial_r, (H, W))    # (1, 6, H, W)
        spatial_norm = _normalize(spatial_up)
        grad_norm    = _normalize(grad_input)
        combined     = _normalize(spatial_norm * grad_norm)

        label = "FAKE" if prob >= 0.5 else "REAL"

        return {
            "spatial_rollout":    spatial_r,
            "temporal_relevance": temporal_r,
            "gradient_input":     grad_input,
            "combined":           combined,
            "prob":               prob,
            "label":              label,
        }
