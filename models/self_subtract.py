"""
models/self_subtract.py

ISTVT Self-Subtract mechanism.

Deepfakes introduce subtle inter-frame inconsistencies in texture, lighting,
and blending that are invisible in any single frame but surface clearly as
residuals between consecutive frames.  Self-subtract makes these residuals
explicit before the attention modules, giving the Temporal Transformer a
stronger signal to attend to.

Operation
---------
  Temporal layout (after both CLS tokens):
    index 0 : temporal CLS  -> kept unchanged (no predecessor)
    index 1 : frame 1       -> kept unchanged (no predecessor)
    index 2 : frame 2 - frame 1
    index 3 : frame 3 - frame 2
    index 4 : frame 4 - frame 3
    index 5 : frame 5 - frame 4
    index 6 : frame 6 - frame 5

  In closed form:  out[:, 2:, :, :] = x[:, 2:, :, :] - x[:, 1:-1, :, :]

  All N spatial tokens at each temporal position are differenced together,
  so spatial structure (including the spatial CLS) is preserved inside each
  frame — only the temporal residual is computed.

No learnable parameters.

Input  : (B, T, N, C)  e.g. (B, 7, 362, 728)
Output : (B, T, N, C)  — same shape
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class SelfSubtract(nn.Module):
    """
    Compute frame_t - frame_(t-1) for temporal positions 2 .. T-1.

    Positions 0 (temporal CLS) and 1 (first real frame) are left untouched.
    The operation is applied identically across all N spatial tokens and all
    C feature channels.

    No learnable parameters.

    Input  : (B, T, N, C)
    Output : (B, T, N, C)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, N, C)
            Full token tensor after positional embedding.

        Returns
        -------
        Tensor  (B, T, N, C)
            Same shape; temporal positions 2..T-1 replaced with differences.
        """
        B, T, N, C = x.shape

        assert T >= 3, (
            f"Need at least 3 temporal positions (CLS + 2 frames) for self-subtract, "
            f"got T={T}."
        )

        # Clone to avoid modifying the input in-place
        out = x.clone()

        # x[:, 2:, :, :]   -> frames at indices 2 .. T-1  (shape: B, T-2, N, C)
        # x[:, 1:-1, :, :] -> frames at indices 1 .. T-2  (shape: B, T-2, N, C)
        # Difference: frame_t - frame_(t-1) for t = 2 .. T-1
        out[:, 2:, :, :] = x[:, 2:, :, :] - x[:, 1:-1, :, :]

        assert out.shape == (B, T, N, C)
        return out
