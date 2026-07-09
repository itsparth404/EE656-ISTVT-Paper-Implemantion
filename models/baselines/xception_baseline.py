"""
Xception baseline for deepfake detection (frame-based).

Wraps the pretrained Xception model from the timm library, replacing
its classification head with a single binary output neuron.

Input  : (B, 3, 300, 300)  — float32, ImageNet-normalised
Output : (B, 1)             — raw logit for BCEWithLogitsLoss
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


class XceptionBaseline(nn.Module):
    """
    Pretrained Xception fine-tuned end-to-end for binary deepfake detection.

    Parameters
    ----------
    pretrained : bool
        Whether to load ImageNet-pretrained weights via timm. Default: True.
    dropout : float
        Drop rate passed to timm; applied before the final linear head.
        Default: 0.5.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.5) -> None:
        super().__init__()
        # timm handles architecture + optional weight download in one call.
        # num_classes=1 → raw scalar logit compatible with BCEWithLogitsLoss.
        self.model = timm.create_model(
            "xception",
            pretrained=pretrained,
            num_classes=1,
            drop_rate=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  Shape (B, 3, H, W)

        Returns
        -------
        torch.Tensor  Shape (B, 1)
        """
        return self.model(x)

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
