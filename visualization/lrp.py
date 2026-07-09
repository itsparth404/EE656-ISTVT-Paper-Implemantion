"""
visualization/lrp.py

Layer-wise Relevance Propagation (LRP) for ISTVT.

Rules implemented
-----------------
  ε-rule (Linear)  : R_i = Σ_j [ (x_i w_{ij}) / (z_j + ε·sgn(z_j)) ] · R_j
  Pass-through     : R_in = R_out  (for LayerNorm — identity approximation)
  Attention rule   : R_in[k] ≈ Σ_q A[q,k] · R_out[q]  (transpose routing)

Coverage
--------
  Provides analytical LRP for the ISTVTClassifier head: Linear(728→1).
  For the encoder, LRP is approximated via attention rollout — see
  visualization/relevance_propagation.py for the full pipeline.

Reference
---------
  Bach et al. "On Pixel-Wise Explanations for Non-Linear Classifier
  Decisions by Layer-Wise Relevance Propagation." PLOS ONE, 2015.
  Montavon et al. "Layer-wise Relevance Propagation: An Overview." 2019.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def lrp_epsilon(
    x:      torch.Tensor,
    weight: torch.Tensor,
    bias:   Optional[torch.Tensor],
    R_out:  torch.Tensor,
    eps:    float = 1e-6,
) -> torch.Tensor:
    """
    ε-rule LRP for a linear layer  y = x @ W.T + b.

    Parameters
    ----------
    x      : (B, D_in)
    weight : (D_out, D_in)
    bias   : (D_out,) or None
    R_out  : (B, D_out)
    eps    : stabiliser

    Returns
    -------
    R_in : (B, D_in)
    """
    z = F.linear(x, weight, bias)                     # (B, D_out)
    z_stable = z + eps * torch.where(
        z >= 0, torch.ones_like(z), -torch.ones_like(z)
    )
    s = R_out / z_stable                               # (B, D_out)
    c = F.linear(s, weight.T)                          # (B, D_in)
    return x * c


def lrp_layernorm(R_out: torch.Tensor) -> torch.Tensor:
    """Identity pass-through for LayerNorm (standard LRP approximation)."""
    return R_out


def lrp_attention(attn_weights: torch.Tensor, R_out: torch.Tensor) -> torch.Tensor:
    """
    Route relevance through an attention weight matrix.

    out[q] = Σ_k A[q,k] · v[k]  →  R_in[k] ≈ Σ_q A[q,k] · R_out[q]

    Parameters
    ----------
    attn_weights : (S, S)  row-normalised attention (softmax output)
    R_out        : (S, D)  relevance of output tokens

    Returns
    -------
    R_in : (S, D)
    """
    return attn_weights.T @ R_out


def lrp_residual(R_out: torch.Tensor, n_branches: int = 2) -> torch.Tensor:
    """Equally split relevance across additive branches of a residual sum."""
    return R_out / n_branches


class ClassifierHeadLRP:
    """
    Analytical LRP through the ISTVTClassifier head.

    Pipeline (reverse)
    ------------------
    logit (B, 1)
      ← Linear(728→1)   [ε-rule]
      ← LayerNorm(728)   [identity]
      ← CLS extraction   [index routing]
    R_cls : (B, 728)

    Usage
    -----
        lrp   = ClassifierHeadLRP()
        R_cls = lrp.propagate(model.classifier, encoder_out)
    """

    def propagate(
        self,
        classifier:  nn.Module,
        encoder_out: torch.Tensor,
        fake_score:  Optional[torch.Tensor] = None,
        eps:         float = 1e-6,
    ) -> torch.Tensor:
        """
        Run LRP through the classifier head.

        Parameters
        ----------
        classifier  : ISTVTClassifier instance
        encoder_out : (B, T, N, C) ISTVT encoder output
        fake_score  : (B, 1) initial relevance.  None → use raw logit.
        eps         : LRP stabiliser

        Returns
        -------
        R_cls : (B, C)  relevance at the joint CLS token
        """
        cls_raw  = encoder_out[:, 0, 0, :]        # (B, C)
        cls_norm = classifier.norm(cls_raw)        # (B, C)
        logit    = classifier.linear(cls_norm)     # (B, 1)

        R = logit.detach() if fake_score is None else fake_score

        R_norm = lrp_epsilon(
            x=cls_norm,
            weight=classifier.linear.weight,
            bias=classifier.linear.bias,
            R_out=R,
            eps=eps,
        )

        return lrp_layernorm(R_norm)               # (B, C)
