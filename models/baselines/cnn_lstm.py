"""
CNN + LSTM baseline for deepfake detection (video-based).

Architecture
------------
    T=6 frames  →  ResNet-18 CNN (per frame)  →  feature sequence
                →  2-layer LSTM               →  final hidden state
                →  Linear(256 → 1)            →  binary logit

The CNN backbone (ResNet-18 without its FC head) encodes each frame
independently into a 512-d feature vector.  The LSTM then models the
temporal relationship across the sequence, and the last hidden state
is fed to a binary classifier.

Input  : (B, 6, 3, 300, 300)  — float32, ImageNet-normalised
Output : (B, 1)                — raw logit for BCEWithLogitsLoss
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class CNNLSTMBaseline(nn.Module):
    """
    ResNet-18 CNN backbone + 2-layer LSTM for video-level deepfake detection.

    Parameters
    ----------
    pretrained   : bool   Load ImageNet-pretrained ResNet-18 weights. Default: True.
    hidden_size  : int    LSTM hidden state dimensionality. Default: 256.
    num_layers   : int    Number of stacked LSTM layers. Default: 2.
    lstm_dropout : float  Dropout probability between LSTM layers (0 if num_layers=1).
                          Default: 0.3.
    """

    def __init__(
        self,
        pretrained:   bool  = True,
        hidden_size:  int   = 256,
        num_layers:   int   = 2,
        lstm_dropout: float = 0.3,
    ) -> None:
        super().__init__()

        # ── CNN backbone ──────────────────────────────────────────────────────
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()     # remove 1000-class head → output: (B, 512)
        self.cnn = backbone

        # ── Temporal LSTM ─────────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size  = 512,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = lstm_dropout if num_layers > 1 else 0.0,
        )

        # ── Binary classifier head ────────────────────────────────────────────
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  Shape (B, T, 3, H, W)  — T=6 frames per clip

        Returns
        -------
        torch.Tensor  Shape (B, 1)
        """
        B, T, C, H, W = x.shape

        # Flatten batch and time axes so all frames pass through CNN in one call
        x_flat   = x.view(B * T, C, H, W)      # (B*T, 3, H, W)
        features = self.cnn(x_flat)             # (B*T, 512)
        features = features.view(B, T, -1)      # (B, T, 512)

        # LSTM: (output, (hn, cn));  hn = (num_layers, B, hidden_size)
        _, (hn, _) = self.lstm(features)
        last_hidden = hn[-1]                    # (B, hidden_size)  — top-layer state

        return self.classifier(last_hidden)     # (B, 1)

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
