"""
models/istvt.py

Complete ISTVT model — Interpretable Spatial-Temporal Video Transformer
for Binary Deepfake Detection.

Full pipeline
-------------
  Input                 (B, 6,   3, 300, 300)
  FeatureExtractor      (B, 6, 728,  19,  19)   Xception Entry Flow
  Tokenizer             (B, 6, 361, 728)         flatten 19x19 -> 361
  SpatialCLSToken       (B, 6, 362, 728)         +1 spatial CLS per frame
  TemporalCLSToken      (B, 7, 362, 728)         +1 temporal CLS frame
  PositionalEmbedding   (B, 7, 362, 728)         learnable position table
  ISTVTEncoder (x12)    (B, 7, 362, 728)         12 transformer blocks
  ISTVTClassifier       (B,  1)                  raw logit

Output
------
  (B, 1)  raw logit — feed to nn.BCEWithLogitsLoss during training,
                       apply torch.sigmoid for inference probabilities.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.feature_extractor    import FrameFeatureExtractor
from models.tokenizer            import Tokenizer
from models.cls_tokens           import SpatialCLSToken, TemporalCLSToken
from models.positional_embedding import PositionalEmbedding
from models.istvt_encoder        import ISTVTEncoder
from models.classifier           import ISTVTClassifier


class ISTVT(nn.Module):
    """
    Interpretable Spatial-Temporal Video Transformer for deepfake detection.

    Parameters
    ----------
    depth       : int    Number of transformer blocks.   Default 12.
    embed_dim   : int    Token feature dimension.        Default 728.
    num_heads   : int    Attention heads per block.      Default 8.
    mlp_ratio   : int    FFN hidden dim multiplier.      Default 4.
    dropout     : float  Attention + FFN dropout.        Default 0.0.
    num_frames  : int    Temporal clips per sample.      Default 6.
    spatial_size: int    Feature map H = W.              Default 19.
    debug       : bool   Print shape at every stage.     Default False.
    """

    # Derived constants (not configurable — fixed by the Xception backbone)
    _FEAT_CHANNELS: int = 728   # C
    _NUM_PATCHES:   int = 361   # 19 x 19
    _N_SPATIAL:     int = 362   # patches + 1 spatial CLS
    _T_TOTAL:       int = 7     # frames  + 1 temporal CLS

    def __init__(
        self,
        depth:        int   = 12,
        embed_dim:    int   = 728,
        num_heads:    int   = 8,
        mlp_ratio:    int   = 4,
        dropout:      float = 0.0,
        num_frames:   int   = 6,
        spatial_size: int   = 19,
        debug:        bool  = False,
    ) -> None:
        super().__init__()
        self.embed_dim   = embed_dim
        self.num_frames  = num_frames
        self.debug       = debug

        # ── Stage 1: feature extraction ───────────────────────────────
        self.feature_extractor = FrameFeatureExtractor()

        # ── Stage 2-3: tokenisation + CLS tokens ─────────────────────
        self.tokenizer    = Tokenizer(spatial_size=spatial_size, embed_dim=embed_dim)
        self.spatial_cls  = SpatialCLSToken(embed_dim=embed_dim)
        self.temporal_cls = TemporalCLSToken(
            num_patches=self._N_SPATIAL,
            embed_dim=embed_dim,
        )

        # ── Stage 4: positional embedding ────────────────────────────
        self.pos_embed = PositionalEmbedding(
            num_frames=self._T_TOTAL,
            num_tokens=self._N_SPATIAL,
            embed_dim=embed_dim,
        )

        # ── Stage 5: transformer encoder ─────────────────────────────
        self.encoder = ISTVTEncoder(
            depth=depth,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            debug=debug,
        )

        # ── Stage 6: classification head ─────────────────────────────
        self.classifier = ISTVTClassifier(embed_dim=embed_dim)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, T, 3, 300, 300)   raw face-crop sequences

        Returns
        -------
        Tensor  (B, 1)   raw logit
        """
        B = x.shape[0]

        def _log(tag: str, t: torch.Tensor) -> None:
            if self.debug:
                print(f"  {tag:<25}: {tuple(t.shape)}")

        _log("Input", x)

        # 1 — Xception Entry Flow: (B,6,3,300,300) -> (B,6,728,19,19)
        x = self.feature_extractor(x)
        assert x.shape[1:] == (self.num_frames, self._FEAT_CHANNELS, 19, 19), (
            f"FeatureExtractor output shape unexpected: {tuple(x.shape)}"
        )
        _log("FeatureExtractor", x)

        # 2 — Tokenize: (B,6,728,19,19) -> (B,6,361,728)
        x = self.tokenizer(x)
        assert x.shape[1:] == (self.num_frames, self._NUM_PATCHES, self.embed_dim), (
            f"Tokenizer output shape unexpected: {tuple(x.shape)}"
        )
        _log("Tokenizer", x)

        # 3a — Spatial CLS: (B,6,361,728) -> (B,6,362,728)
        x = self.spatial_cls(x)
        assert x.shape[1:] == (self.num_frames, self._N_SPATIAL, self.embed_dim), (
            f"SpatialCLS output shape unexpected: {tuple(x.shape)}"
        )
        _log("SpatialCLS", x)

        # 3b — Temporal CLS: (B,6,362,728) -> (B,7,362,728)
        x = self.temporal_cls(x)
        assert x.shape[1:] == (self._T_TOTAL, self._N_SPATIAL, self.embed_dim), (
            f"TemporalCLS output shape unexpected: {tuple(x.shape)}"
        )
        _log("TemporalCLS", x)

        # 4 — Positional embedding: (B,7,362,728) -> (B,7,362,728)
        x = self.pos_embed(x)
        assert x.shape[1:] == (self._T_TOTAL, self._N_SPATIAL, self.embed_dim), (
            f"PositionalEmbedding output shape unexpected: {tuple(x.shape)}"
        )
        _log("PositionalEmbedding", x)

        # 5 — Encoder (12 blocks): (B,7,362,728) -> (B,7,362,728)
        x = self.encoder(x)
        assert x.shape[1:] == (self._T_TOTAL, self._N_SPATIAL, self.embed_dim), (
            f"Encoder output shape unexpected: {tuple(x.shape)}"
        )
        _log("Encoder", x)

        # 6 — Classifier: (B,7,362,728) -> (B,1)
        logit = self.classifier(x)
        assert logit.shape == (B, 1), (
            f"Classifier output shape unexpected: {tuple(logit.shape)}"
        )
        _log("Classifier", logit)

        return logit

    # ------------------------------------------------------------------
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Run inference and return binary labels (0=Real, 1=Fake).

        Parameters
        ----------
        x         : Tensor  (B, T, 3, 300, 300)
        threshold : float   Default 0.5

        Returns
        -------
        Tensor  (B, 1)  int64 labels
        """
        with torch.no_grad():
            prob = torch.sigmoid(self.forward(x))
        return (prob >= threshold).long()

    # ------------------------------------------------------------------
    def summary(self) -> None:
        """Print parameter counts and a high-level architecture overview."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen    = total - trainable

        SEP = "=" * 52
        print(SEP)
        print("ISTVT Model Summary")
        print(SEP)
        print(f"  {'Stage':<25}  {'Module'}")
        print(f"  {'-'*25}  {'-'*22}")
        stages = [
            ("FeatureExtractor",  self.feature_extractor),
            ("Tokenizer",         self.tokenizer),
            ("SpatialCLS",        self.spatial_cls),
            ("TemporalCLS",       self.temporal_cls),
            ("PositionalEmbed",   self.pos_embed),
            ("Encoder (x12)",     self.encoder),
            ("Classifier",        self.classifier),
        ]
        for name, module in stages:
            n = sum(p.numel() for p in module.parameters())
            print(f"  {name:<25}  {n:>12,} params")
        print(f"  {'-'*25}  {'-'*22}")
        print(f"  {'Total':<25}  {total:>12,} params")
        print(f"  {'Trainable':<25}  {trainable:>12,} params")
        print(f"  {'Frozen':<25}  {frozen:>12,} params")
        print(SEP)


# ── Self-contained test ───────────────────────────────────────────────────────

def _test() -> None:
    SEP = "=" * 52

    # ── Instantiate ───────────────────────────────────────────────────
    model = ISTVT(depth=12, debug=True)
    model.eval()

    # ── Forward pass ──────────────────────────────────────────────────
    x = torch.randn(2, 6, 3, 300, 300)

    print(SEP)
    print("ISTVT End-to-End Forward Pass")
    print(SEP)

    with torch.no_grad():
        logit = model(x)

    print(SEP)
    print(f"Final output shape : {logit.shape}")
    print(SEP)

    # ── Assertions ────────────────────────────────────────────────────
    assert logit.shape == torch.Size([2, 1]), (
        f"Expected torch.Size([2, 1]), got {logit.shape}"
    )

    prob = torch.sigmoid(logit)
    assert ((prob >= 0) & (prob <= 1)).all(), "Probabilities out of [0, 1]."

    pred = model.predict(x)
    assert pred.shape == torch.Size([2, 1])
    assert pred.dtype == torch.int64

    print("All assertions passed.")
    print(SEP)

    # ── Summary ───────────────────────────────────────────────────────
    model.summary()


if __name__ == "__main__":
    _test()
