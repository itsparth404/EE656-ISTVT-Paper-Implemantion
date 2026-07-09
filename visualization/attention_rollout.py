"""
visualization/attention_rollout.py

Attention Rollout for ISTVT's dual spatial-temporal transformer.

Reference
---------
"Quantifying Attention Flow in Transformers"
Abnar & Zuidema, ACL 2020.  https://arxiv.org/abs/2005.00928

Quick usage
-----------
    rollout = AttentionRollout()
    rollout.enable(model)

    with torch.no_grad():
        model(clip)                # forward fills attention buffers

    spatial  = rollout.get_spatial_heatmap(model)    # (1, 6, 19, 19)
    temporal = rollout.get_temporal_relevance(model) # (1, 6)
    rollout.disable(model)
"""

from __future__ import annotations

from typing import List

import torch

# ISTVT import is done at call-site via type annotation only to avoid circular imports


class AttentionRollout:
    """
    Attention rollout for ISTVT's dual spatial-temporal attention.

    Parameters
    ----------
    discard_ratio : float
        Fraction of smallest attention weights to zero before rollout
        (noise suppression). Range [0, 1). Default 0.0.
    """

    def __init__(self, discard_ratio: float = 0.0) -> None:
        self.discard_ratio = discard_ratio

    # ── Model setup ───────────────────────────────────────────────────────────

    def enable(self, model) -> None:
        """Turn on attention-weight capture for all encoder blocks."""
        for block in model.encoder.blocks:
            block.spatial_attn.save_attn_weights  = True
            block.spatial_attn.detach_weights     = True
            block.temporal_attn.save_attn_weights = True
            block.temporal_attn.detach_weights    = True

    def disable(self, model) -> None:
        """Turn off capture and clear stored weights."""
        for block in model.encoder.blocks:
            block.spatial_attn.save_attn_weights  = False
            block.temporal_attn.save_attn_weights = False
            block.spatial_attn.attention_weights  = None
            block.temporal_attn.attention_weights = None

    # ── Attention collection ──────────────────────────────────────────────────

    def _collect_spatial(self, model) -> List[torch.Tensor]:
        """Return list of (B, T, num_heads, N, N) spatial attention tensors, one per block."""
        return [
            block.spatial_attn.attention_weights.cpu()
            for block in model.encoder.blocks
            if block.spatial_attn.attention_weights is not None
        ]

    def _collect_temporal(self, model) -> List[torch.Tensor]:
        """Return list of (B, N, num_heads, T, T) temporal attention tensors, one per block."""
        return [
            block.temporal_attn.attention_weights.cpu()
            for block in model.encoder.blocks
            if block.temporal_attn.attention_weights is not None
        ]

    # ── Rollout algorithm ─────────────────────────────────────────────────────

    def _rollout(self, attentions: List[torch.Tensor]) -> torch.Tensor:
        """
        Accumulate attention across layers.

        Input shape per layer: (B, X, heads, S, S)
          X = T for spatial case (one attention matrix per temporal position)
          X = N for temporal case (one attention matrix per spatial position)

        Algorithm (Abnar & Zuidema 2020)
        ---------------------------------
        1. Mean over heads         → (B, X, S, S)
        2. Add identity (residual) → add skip connection
        3. Row-normalise           → rows sum to 1
        4. Multiply with rollout from previous layer

        Returns
        -------
        rollout : (B, X, S, S)
        """
        if not attentions:
            raise RuntimeError("No attention maps collected. Did you call enable() first?")

        B, X, heads, S, _ = attentions[0].shape
        eye     = torch.eye(S, device=attentions[0].device)
        rollout = eye.unsqueeze(0).unsqueeze(0).expand(B, X, S, S).clone()

        for attn in attentions:
            avg = attn.mean(dim=2)   # (B, X, S, S)

            if self.discard_ratio > 0.0:
                flat     = avg.reshape(B * X, S * S)
                n_discard = int(self.discard_ratio * S * S)
                if n_discard > 0:
                    _, idx = flat.topk(n_discard, dim=-1, largest=False)
                    flat.scatter_(-1, idx, 0.0)
                avg = flat.reshape(B, X, S, S)

            avg = avg + eye.unsqueeze(0).unsqueeze(0)
            avg = avg / avg.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            rollout = torch.bmm(
                avg.reshape(B * X, S, S),
                rollout.reshape(B * X, S, S),
            ).reshape(B, X, S, S)

        return rollout

    # ── Public API ────────────────────────────────────────────────────────────

    def get_spatial_heatmap(self, model, spatial_size: int = 19) -> torch.Tensor:
        """
        Compute per-frame spatial attention heatmap via rollout.

        High values indicate patches the model attends to most when predicting FAKE.

        Parameters
        ----------
        model        : ISTVT (forward pass must have been run with enable() active)
        spatial_size : H = W of the feature grid (19 for 300×300 input)

        Returns
        -------
        (B, 6, spatial_size, spatial_size)  — temporal CLS excluded
        """
        attentions = self._collect_spatial(model)
        rollout    = self._rollout(attentions)   # (B, T=7, N=362, N=362)

        B, T, N, _ = rollout.shape
        T_real      = T - 1         # exclude temporal CLS at T[0]
        N_patches   = N - 1         # exclude spatial CLS at N[0]

        assert N_patches == spatial_size ** 2, (
            f"Expected {spatial_size**2} patches, got {N_patches}."
        )

        # Row 0 = CLS token's attention over all others
        cls_row    = rollout[:, :, 0, :]      # (B, T=7, N=362)

        # Drop temporal CLS (index 0) and spatial CLS (index 0)
        patch_attn = cls_row[:, 1:, 1:]      # (B, 6, 361)

        return patch_attn.reshape(B, T_real, spatial_size, spatial_size)

    def get_temporal_relevance(self, model) -> torch.Tensor:
        """
        Compute per-frame temporal relevance from the temporal CLS token.

        High values → model found stronger manipulation evidence in that frame.

        Returns
        -------
        (B, 6)  — temporal CLS excluded
        """
        attentions = self._collect_temporal(model)
        rollout    = self._rollout(attentions)   # (B, N=362, T=7, T=7)

        # Spatial pos 0 = spatial CLS; temporal pos 0 = temporal CLS
        # rollout[:, 0, 0, :] = how temporal CLS aggregates from each frame
        cls_row = rollout[:, 0, 0, :]   # (B, T=7)

        return cls_row[:, 1:]            # (B, 6) — drop temporal CLS

    def get_last_layer_spatial(self, model, spatial_size: int = 19) -> torch.Tensor:
        """Last-layer spatial attention (no rollout accumulation), for comparison."""
        attentions = self._collect_spatial(model)
        if not attentions:
            raise RuntimeError("No spatial attention maps found.")
        last    = attentions[-1]              # (B, T, heads, N, N)
        avg     = last.mean(dim=2)            # (B, T, N, N)
        cls_row = avg[:, 1:, 0, 1:]          # (B, 6, 361)
        B       = cls_row.shape[0]
        return cls_row.reshape(B, 6, spatial_size, spatial_size)
