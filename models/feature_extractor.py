"""
models/feature_extractor.py

Xception Entry Flow — per-frame spatial feature extractor for ISTVT.

Why Xception Entry Flow?
------------------------
ISTVT uses the Xception Entry Flow as its backbone for three reasons:

  1. Efficiency — Depthwise separable convolutions split a standard conv into
     depthwise (spatial) + pointwise (channel) steps, reducing FLOPs by ~8-9x.
     This matters because every forward pass processes T=6 frames simultaneously.

  2. Texture sensitivity — Xception (pretrained on ImageNet) excels at detecting
     fine-grained texture anomalies: blending boundaries, colour inconsistencies,
     and frequency artefacts that are the hallmarks of deepfake manipulation.

  3. Spatial resolution — The Entry Flow maps a 300x300 face crop to a
     19x19x728 feature volume, preserving enough spatial granularity for the
     downstream attention modules to localise artefacts within the face.

Input / Output
--------------
  Sequence input  : (B, T,   3, 300, 300)
  Sequence output : (B, T, 728,  19,  19)

  Internally each frame is processed independently:
    reshape (B,T,3,300,300) → (B*T,3,300,300) → Entry Flow
    → (B*T,728,19,19) → reshape → (B,T,728,19,19)

Integration with ISTVT
-----------------------
  FrameFeatureExtractor          →  SpatialTransformer   →  TemporalTransformer  →  Classifier
  (B,T,728,19,19)                   (intra-frame attn)      (inter-frame attn)      (B,2)

Dimension trace (300x300 input)
--------------------------------
  Stage                                 Output
  Initial Conv(3→32, stride=2)+BN+ReLU  (B, 32, 150, 150)
  Initial Conv(32→64, pad=1)+BN+ReLU   (B, 64, 150, 150)
  EntryBlock(64→128) + MaxPool          (B, 128,  75,  75)
  EntryBlock(128→256) + MaxPool         (B, 256,  38,  38)
  EntryBlock(256→728) + MaxPool         (B, 728,  19,  19)

Reference: Chollet, F. "Xception: Deep Learning with Depthwise Separable
Convolutions." CVPR 2017.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── Building blocks ───────────────────────────────────────────────────────────

class SeparableConv2d(nn.Module):
    """
    Depthwise separable convolution (Xception style).

    Decomposes a standard k×k conv into:
      1. Depthwise  — one k×k filter per input channel (groups=in_channels)
      2. Pointwise  — 1×1 conv that mixes channels

    This factorisation reduces parameters and FLOPs while retaining
    the same representational power for sufficiently deep networks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        # Depthwise: each channel filtered independently
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            padding=padding, groups=in_channels, bias=False,
        )
        # Pointwise: 1x1 conv projects to the desired number of output channels
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class EntryFlowBlock(nn.Module):
    """
    One residual block in the Xception Entry Flow.

    Each block applies two depthwise separable convolutions followed by
    max-pooling (stride=2) to halve the spatial dimensions.  A 1x1
    shortcut convolution (also stride=2) aligns channels and spatial size
    for the residual addition.

    Activation placement follows the original Xception paper:
      - start_with_relu=False  (first block)  : SepConv → BN → ReLU → SepConv → BN → Pool
      - start_with_relu=True   (later blocks) : ReLU → SepConv → BN → ReLU → SepConv → BN → Pool

    The difference exists because the first Entry Flow block receives input
    that is already ReLU-activated (from the initial convolution stack),
    while later blocks receive residual-summed outputs with no trailing ReLU.

    Parameters
    ----------
    in_channels : int
        Channels of the input feature map.
    out_channels : int
        Channels of the output feature map (and the skip-connection target).
    start_with_relu : bool
        Whether to apply ReLU before the first SeparableConv.
        Set False for the first Entry Flow block; True for all subsequent ones.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        start_with_relu: bool = True,
    ) -> None:
        super().__init__()

        self.start_with_relu = start_with_relu

        # ── Main path ──────────────────────────────────────────────────────
        # First separable conv: in_channels → out_channels
        self.sep_conv1 = SeparableConv2d(in_channels, out_channels)
        self.bn1       = nn.BatchNorm2d(out_channels)

        # Second separable conv: out_channels → out_channels (deepens representation)
        self.sep_conv2 = SeparableConv2d(out_channels, out_channels)
        self.bn2       = nn.BatchNorm2d(out_channels)

        # Max-pool halves spatial dimensions (same as stride-2 shortcut)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ── Skip connection ────────────────────────────────────────────────
        # 1x1 conv with stride=2 matches both channels and spatial size to
        # the main path output so the residual addition is dimension-safe.
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute residual before modifying x
        residual = self.skip(x)

        # Main path
        if self.start_with_relu:
            x = F.relu(x)

        x = self.sep_conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.sep_conv2(x)
        x = self.bn2(x)

        x = self.pool(x)

        # Residual addition — no activation after the sum (next block handles it)
        return x + residual


# ── Xception Entry Flow ───────────────────────────────────────────────────────

class XceptionEntryFlow(nn.Module):
    """
    Xception Entry Flow for a single frame.

    Takes a (B, 3, H, W) image tensor and returns (B, 728, H/16, W/16)
    feature maps.  For H=W=300 this is (B, 728, 19, 19).

    Architecture (Chollet 2017, Section 3):
      Conv(3→32, stride=2) + BN + ReLU
      Conv(32→64)          + BN + ReLU
      EntryBlock(64→128)              ← start_with_relu=False
      EntryBlock(128→256)             ← start_with_relu=True
      EntryBlock(256→728)             ← start_with_relu=True
    """

    def __init__(self) -> None:
        super().__init__()

        # ── Initial standard convolutions ──────────────────────────────────
        # These establish basic edge and colour features before the
        # depthwise separable blocks take over.
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(64)

        # ── Entry Flow residual blocks ─────────────────────────────────────
        # Block 1: 64→128, no leading ReLU (input already activated)
        self.block1 = EntryFlowBlock(64,  128, start_with_relu=False)
        # Block 2: 128→256, leading ReLU (input is residual-added, unactivated)
        self.block2 = EntryFlowBlock(128, 256, start_with_relu=True)
        # Block 3: 256→728, leading ReLU
        self.block3 = EntryFlowBlock(256, 728, start_with_relu=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  shape (B, 3, H, W)

        Returns
        -------
        torch.Tensor  shape (B, 728, H/16, W/16)
        """
        # Initial conv stack: (B, 3, 300, 300) → (B, 64, 150, 150)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # Entry Flow blocks: 150 → 75 → 38 → 19
        x = self.block1(x)   # (B, 128,  75,  75)
        x = self.block2(x)   # (B, 256,  38,  38)
        x = self.block3(x)   # (B, 728,  19,  19)

        return x


# ── Frame Feature Extractor (sequence-aware wrapper) ─────────────────────────

class FrameFeatureExtractor(nn.Module):
    """
    Per-frame feature extractor for ISTVT temporal sequences.

    Wraps ``XceptionEntryFlow`` so it operates on video sequences
    (B, T, C, H, W) by processing all T frames in a single batched
    forward pass through the shared backbone, then restoring the
    temporal dimension.

    Sharing weights across frames is intentional: the same network
    must learn to extract artifact-discriminative features regardless
    of temporal position, and the ISTVT temporal transformer is
    responsible for modelling how these features evolve over time.

    Parameters
    ----------
    in_channels : int
        Input colour channels.  Always 3 (RGB) for ISTVT.
    out_channels : int
        Feature map channels produced by the Entry Flow.  Fixed at 728
        by the Xception architecture; exposed as a parameter for testing.

    Example
    -------
    >>> extractor = FrameFeatureExtractor()
    >>> x = torch.randn(2, 6, 3, 300, 300)   # (B=2, T=6, C, H, W)
    >>> features = extractor(x)
    >>> features.shape
    torch.Size([2, 6, 728, 19, 19])
    """

    # Expected output channels after Entry Flow
    OUT_CHANNELS: int = 728

    def __init__(self) -> None:
        super().__init__()
        self.backbone = XceptionEntryFlow()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  shape (B, T, C, H, W)
            Batch of temporal sequences of face crops.

        Returns
        -------
        torch.Tensor  shape (B, T, 728, H', W')
            Per-frame feature maps with H'=H/16, W'=W/16.
            For 300x300 input: (B, T, 728, 19, 19).
        """
        B, T, C, H, W = x.shape

        # Merge batch and time so every frame is processed in one pass.
        # The backbone sees (B*T, C, H, W) — no temporal information at
        # this stage; that is handled by the transformer modules downstream.
        x_flat = x.view(B * T, C, H, W)          # (B*T, C, H, W)

        feat_flat = self.backbone(x_flat)          # (B*T, 728, H', W')

        _, F_ch, H_out, W_out = feat_flat.shape

        # Restore temporal dimension: (B*T, 728, H', W') → (B, T, 728, H', W')
        features = feat_flat.view(B, T, F_ch, H_out, W_out)

        # Sanity check — catches architecture mismatches early in development
        assert features.shape[2] == self.OUT_CHANNELS, (
            f"Expected {self.OUT_CHANNELS} feature channels, got {features.shape[2]}"
        )

        return features

    def freeze_backbone(self) -> None:
        """
        Freeze all Entry Flow weights (useful for fine-tuning only the
        downstream transformer modules).
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Re-enable gradient flow through the Entry Flow backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_parameters(self) -> Tuple[int, int]:
        """Return (trainable_params, total_params)."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total
