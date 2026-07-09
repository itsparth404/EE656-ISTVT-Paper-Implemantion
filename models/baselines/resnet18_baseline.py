"""
ResNet-18 baseline for deepfake detection (frame-based).

Uses the torchvision pretrained ResNet-18 backbone, replacing the final
1000-class classification head with a single binary output neuron.

Input  : (B, 3, 300, 300)  — float32, ImageNet-normalised
Output : (B, 1)             — raw logit for BCEWithLogitsLoss
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Baseline(nn.Module):
    """
    Pretrained ResNet-18 fine-tuned end-to-end for binary deepfake detection.

    Parameters
    ----------
    pretrained : bool
        Whether to load ImageNet V1 pretrained weights. Default: True.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = resnet18(weights=weights)
        # Replace 1000-class head with single binary neuron
        in_features = self.model.fc.in_features       # 512 for ResNet-18
        self.model.fc = nn.Linear(in_features, 1)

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
