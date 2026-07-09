"""
visualization/deep_taylor.py

Deep Taylor Decomposition (DTD) for ISTVT.

Theory
------
DTD anchors LRP at the nearest 'root' of each neuron's pre-activation:
  - ε-rule: same as LRP for linear layers (default for classifier head)
  - w²-rule: conservative non-negative attribution using squared weights
  - z⁺-rule: only positive inputs × positive weights contribute

For the ISTVTClassifier head (single Linear layer), DTD and LRP produce
very similar results. The main difference is the initialisation rule.

Reference
---------
  Montavon et al. "Explaining Nonlinear Classification Decisions with Deep
  Taylor Decomposition." Pattern Recognition, 2017.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from visualization.lrp import ClassifierHeadLRP, lrp_epsilon, lrp_layernorm


def dtd_w2_rule(
    x:      torch.Tensor,
    weight: torch.Tensor,
    R_out:  torch.Tensor,
    eps:    float = 1e-8,
) -> torch.Tensor:
    """
    DTD w²-rule (Montavon et al. 2017).

    Conservative: always non-negative relevance.
    R_i = Σ_j (w_{ij}² / Σ_{i'} w_{i'j}²) · R_j

    Parameters
    ----------
    x      : (B, D_in)
    weight : (D_out, D_in)
    R_out  : (B, D_out)
    eps    : stabiliser

    Returns
    -------
    R_in : (B, D_in)
    """
    w2    = weight ** 2
    denom = w2.sum(dim=1, keepdim=True) + eps
    return R_out @ (w2 / denom)


def dtd_zplus_rule(
    x:      torch.Tensor,
    weight: torch.Tensor,
    bias:   Optional[torch.Tensor],
    R_out:  torch.Tensor,
    eps:    float = 1e-8,
) -> torch.Tensor:
    """
    DTD z⁺-rule: only positive inputs × positive weights.

    Parameters
    ----------
    x      : (B, D_in)
    weight : (D_out, D_in)
    bias   : ignored
    R_out  : (B, D_out)
    eps    : stabiliser

    Returns
    -------
    R_in : (B, D_in)
    """
    x_pos  = x.clamp(min=0)
    w_pos  = weight.clamp(min=0)
    z_pos  = x_pos @ w_pos.T + eps
    s      = R_out / z_pos
    c      = s @ w_pos
    return x_pos * c


class DeepTaylorDecomposer:
    """
    Deep Taylor Decomposition for the ISTVT classification head.

    Usage
    -----
        dtd   = DeepTaylorDecomposer()
        R_cls = dtd.decompose(model.classifier, encoder_output)
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps       = eps
        self._lrp_head = ClassifierHeadLRP()

    def decompose(
        self,
        classifier:  nn.Module,
        encoder_out: torch.Tensor,
        use_w2_rule: bool = False,
    ) -> torch.Tensor:
        """
        Decompose prediction into CLS token relevance.

        Parameters
        ----------
        classifier  : ISTVTClassifier
        encoder_out : (B, T, N, C)
        use_w2_rule : use DTD w²-rule instead of ε-rule. Default False.

        Returns
        -------
        R_cls : (B, C)
        """
        cls_raw  = encoder_out[:, 0, 0, :]
        cls_norm = classifier.norm(cls_raw)
        logit    = classifier.linear(cls_norm)
        R        = logit.detach()

        if use_w2_rule:
            R_norm = dtd_w2_rule(
                x=cls_norm, weight=classifier.linear.weight,
                R_out=R, eps=self.eps,
            )
        else:
            R_norm = lrp_epsilon(
                x=cls_norm, weight=classifier.linear.weight,
                bias=classifier.linear.bias, R_out=R, eps=self.eps,
            )

        return lrp_layernorm(R_norm)

    def decompose_ffn(
        self,
        ffn:   nn.Module,
        x:     torch.Tensor,
        R_out: torch.Tensor,
    ) -> torch.Tensor:
        """
        Decompose relevance through an FFN block (z⁺-rule + GELU gating).

        Parameters
        ----------
        ffn   : FeedForward module (ffn.net: [Linear, GELU, Dropout, Linear])
        x     : (B, D) FFN input
        R_out : (B, D) incoming relevance

        Returns
        -------
        R_in : (B, D)
        """
        net  = ffn.net
        h    = net[0](x)        # Linear → (B, 4D)
        h_a  = net[1](h)        # GELU
        h_d  = net[2](h_a)      # Dropout (identity at eval)
        # net[3] is the second Linear (4D → D); R_out is already at output dim

        # Backprop through second Linear (ε-rule)
        R_h_d = lrp_epsilon(x=h_d, weight=net[3].weight,
                             bias=net[3].bias, R_out=R_out, eps=self.eps)

        # GELU: gate by pre-activation sign
        R_h = R_h_d * (h > 0).float()

        # Backprop through first Linear (z⁺-rule)
        return dtd_zplus_rule(x=x, weight=net[0].weight,
                               bias=net[0].bias, R_out=R_h, eps=self.eps)
