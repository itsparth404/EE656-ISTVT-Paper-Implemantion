"""
evaluate.py — Load best_model.pth and evaluate on the test split.

Usage
-----
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from datasets.dataloaders import get_dataloaders
from models.istvt import ISTVT
from utils.checkpoint import load_checkpoint
from utils.metrics import print_report, compute_metrics
from utils.seed import set_seed


# ── Evaluation loop ───────────────────────────────────────────────────────────

def run_evaluation(
    model:  torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
) -> Tuple[List[int], List[int], List[float]]:
    """
    Collect ground-truth labels, predictions, and probabilities over the loader.

    Returns
    -------
    (y_true, y_pred, y_prob)
    """
    model.eval()
    all_labels: List[int]   = []
    all_preds:  List[int]   = []
    all_probs:  List[float] = []

    with torch.no_grad():
        for frames, labels in tqdm(loader, desc="Evaluating", dynamic_ncols=True):
            frames = frames.to(device, non_blocking=True)
            logit  = model(frames)                              # (B, 1)
            probs  = torch.sigmoid(logit).squeeze(1).cpu()
            preds  = (probs >= 0.5).long()

            all_labels.extend(labels.tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())

    return all_labels, all_preds, all_probs


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ISTVT on the test split")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(config.CHECKPOINT_DIR / config.BEST_CKPT),
        help="Path to model checkpoint (default: checkpoints/best_model.pth)",
    )
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    set_seed(config.SEED)
    device = config.DEVICE

    # ── Data ───────────────────────────────────────────────────────────
    _, _, test_loader = get_dataloaders(
        batch_size  = args.batch_size,
        num_workers = config.NUM_WORKERS,
    )
    print(f"Test sequences : {len(test_loader.dataset)}")

    # ── Model ──────────────────────────────────────────────────────────
    model = ISTVT(
        depth     = config.DEPTH,
        embed_dim = config.EMBED_DIM,
        num_heads = config.NUM_HEADS,
    ).to(device)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    load_checkpoint(ckpt_path, model, device=device)
    print(f"Loaded checkpoint : {ckpt_path}")
    print(f"Device            : {device}\n")

    # ── Evaluate ───────────────────────────────────────────────────────
    y_true, y_pred, y_prob = run_evaluation(model, test_loader, device)

    # ── Report ─────────────────────────────────────────────────────────
    print_report(y_true, y_pred, y_prob)


if __name__ == "__main__":
    main()
