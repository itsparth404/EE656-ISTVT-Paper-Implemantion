"""
Smoke-test for the ISTVT dataset and DataLoader pipeline.

Run from the project root:
    python test_dataset.py

What this script verifies
--------------------------
1. All three splits (train / val / test) load without errors.
2. Class distribution and sequence counts are printed.
3. A single sample has the expected shape: (T, C, H, W) = (6, 3, 300, 300).
4. DataLoaders produce batches of shape (B, 6, 3, 300, 300).
5. Label tensors have shape (B,).
"""

import logging
import sys
from pathlib import Path

import torch

# Project root must be on sys.path so the 'datasets' package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level  = logging.INFO,
    format = "%(levelname)s — %(message)s",
)

from datasets.istvt_dataset import ISTVTDataset
from datasets.dataloaders import get_dataloaders


def main() -> None:
    print("=" * 60)
    print("  ISTVT Dataset Pipeline — Smoke-test")
    print("=" * 60)

    # ── 1. Instantiate all splits and print stats ─────────────────────────
    print("\n[1] Dataset statistics")
    for split in ("train", "val", "test"):
        ds = ISTVTDataset(split=split)
        ds.print_stats()

    # ── 2. Single-sample shape check ──────────────────────────────────────
    print("\n[2] Single-sample verification")
    train_ds = ISTVTDataset(split="train")
    sample, label = train_ds[0]

    print(f"  sample.shape : {sample.shape}")
    print(f"  label        : {label}  (0=real, 1=fake)")

    assert sample.shape == torch.Size([6, 3, 300, 300]), (
        f"Expected torch.Size([6, 3, 300, 300]), got {tuple(sample.shape)}"
    )
    assert sample.dtype == torch.float32, "Expected float32 tensor"
    print("  Shape and dtype OK")

    # ── 3. DataLoader batch check ─────────────────────────────────────────
    print("\n[3] DataLoader batch verification")
    # num_workers=0: avoids multiprocessing spawn overhead during the test
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size  = 4,
        num_workers = 0,
        pin_memory  = False,   # False so this runs on CPU without warnings
    )

    batch_frames, batch_labels = next(iter(train_loader))

    print(f"\nBatch shape  :")
    print(f"  {batch_frames.shape}")
    print(f"Labels shape :")
    print(f"  {batch_labels.shape}")

    assert batch_frames.shape[1:] == torch.Size([6, 3, 300, 300]), (
        f"Unexpected batch shape: {tuple(batch_frames.shape)}"
    )
    assert batch_labels.shape == torch.Size([4]), (
        f"Unexpected labels shape: {tuple(batch_labels.shape)}"
    )

    # ── 4. DataLoader sizes ───────────────────────────────────────────────
    print(f"\n[4] DataLoader sizes  (batch_size=4)")
    print(f"  train batches : {len(train_loader)}")
    print(f"  val batches   : {len(val_loader)}")
    print(f"  test batches  : {len(test_loader)}")

    # ── Done ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  All checks passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
