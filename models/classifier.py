"""
models/classifier.py

ISTVT Classification Head — Binary deepfake detector.

The encoder output is (B, 7, 362, 728).  After 12 transformer blocks the
temporal CLS token (temporal index 0) has attended to every frame, and its
spatial CLS sub-token (spatial index 0) has attended to every patch within
each of those frames.  The vector at [B, 0, 0, 728] therefore carries a
globally-aware summary of the entire video clip.

Extraction and projection
-------------------------
  x[:, 0, 0, :]         -> (B, 728)   temporal-CLS / spatial-CLS vector
  LayerNorm(728)         -> (B, 728)   stabilise the final representation
  Linear(728 -> 1)       -> (B, 1)    raw logit

Output convention
-----------------
  logit > 0  =>  Fake   (label 1)
  logit < 0  =>  Real   (label 0)

  Compatible with nn.BCEWithLogitsLoss, which applies sigmoid internally,
  keeping the forward pass numerically stable.

Input  : (B, 7, 362, 728)   — ISTVT encoder output
Output : (B, 1)             — raw logit per sample
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class ISTVTClassifier(nn.Module):
    """
    Binary classification head for ISTVT.

    Reads the joint temporal-CLS / spatial-CLS token produced by the encoder,
    normalises it, and projects it to a single logit.

    Parameters
    ----------
    embed_dim : int   Feature dimension of the encoder output.  Default 728.

    Inputs
    ------
    x : Tensor  (B, T, N, C)  — encoder output, T >= 1, N >= 1

    Returns
    -------
    Tensor  (B, 1)  — raw logit (no sigmoid applied)
    """

    # Positions of the CLS tokens set during token preparation
    TEMPORAL_CLS_IDX: int = 0   # first temporal position
    SPATIAL_CLS_IDX:  int = 0   # first spatial position within each frame

    def __init__(self, embed_dim: int = 728) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        self.norm   = nn.LayerNorm(embed_dim)
        self.linear = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, N, C)

        Returns
        -------
        Tensor  (B, 1)
        """
        B, T, N, C = x.shape

        assert C == self.embed_dim, (
            f"embed_dim mismatch: expected {self.embed_dim}, got {C}."
        )
        assert T >= 1, "Temporal dimension must be at least 1."
        assert N >= 1, "Spatial dimension must be at least 1."

        # Extract the joint CLS vector: (B, C)
        cls = x[:, self.TEMPORAL_CLS_IDX, self.SPATIAL_CLS_IDX, :]

        assert cls.shape == (B, C), (
            f"CLS extraction shape mismatch: expected ({B}, {C}), got {tuple(cls.shape)}."
        )

        # Normalise + project: (B, C) -> (B, 1)
        logit = self.linear(self.norm(cls))

        assert logit.shape == (B, 1), (
            f"Output shape mismatch: expected ({B}, 1), got {tuple(logit.shape)}."
        )
        return logit

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Convenience method — returns binary predictions (0=Real, 1=Fake).

        Parameters
        ----------
        x         : Tensor  (B, T, N, C)
        threshold : float   Sigmoid threshold.  Default 0.5.

        Returns
        -------
        Tensor  (B, 1)  — int64 labels {0, 1}
        """
        with torch.no_grad():
            prob = torch.sigmoid(self.forward(x))
        return (prob >= threshold).long()

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim} -> 1"


# ── Self-contained test ───────────────────────────────────────────────────────

def _test() -> None:
    B, T, N, C = 2, 7, 362, 728

    classifier = ISTVTClassifier(embed_dim=C)
    classifier.eval()

    SEP = "=" * 52
    print(SEP)
    print("ISTVT Classification Head")
    print(SEP)

    x = torch.randn(B, T, N, C)
    print(f"Encoder output : {tuple(x.shape)}")

    with torch.no_grad():
        cls_vec = x[:, 0, 0, :]
        print(f"CLS vector     : {tuple(cls_vec.shape)}")

        logit = classifier(x)
        print(f"Logit output   : {tuple(logit.shape)}")

        prob  = torch.sigmoid(logit)
        print(f"Probability    : {tuple(prob.shape)}")

        pred  = classifier.predict(x)
        print(f"Prediction     : {tuple(pred.shape)}  values={pred.squeeze().tolist()}")

    print(SEP)

    # ── Loss compatibility ─────────────────────────────────────────────
    criterion = nn.BCEWithLogitsLoss()
    labels    = torch.tensor([[1.0], [0.0]])   # Fake, Real
    loss      = criterion(logit, labels)
    print(f"BCEWithLogitsLoss : {loss.item():.4f}")
    print(SEP)

    # ── Shape assertions ───────────────────────────────────────────────
    assert logit.shape == (B, 1),       f"logit: {tuple(logit.shape)}"
    assert prob.shape  == (B, 1),       f"prob:  {tuple(prob.shape)}"
    assert pred.shape  == (B, 1),       f"pred:  {tuple(pred.shape)}"
    assert ((prob >= 0) & (prob <= 1)).all(), "Probabilities out of [0, 1]."

    print("All assertions passed.")


if __name__ == "__main__":
    _test()
