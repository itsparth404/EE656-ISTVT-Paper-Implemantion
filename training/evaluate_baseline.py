"""
Baseline evaluation pipeline for deepfake detection.

Loads a trained checkpoint, runs inference on the test split, generates
per-model diagnostic plots and a multi-model comparison report.

Usage
-----
    # Evaluate one model
    python -m training.evaluate_baseline --model xception
    python -m training.evaluate_baseline --model resnet18
    python -m training.evaluate_baseline --model cnn_lstm

    # Evaluate all baselines and generate comparison table
    python -m training.evaluate_baseline --all

Output files
------------
    results/baselines/
    ├── xception_confusion_matrix.png
    ├── xception_roc.png
    ├── resnet18_confusion_matrix.png
    ├── resnet18_roc.png
    ├── cnn_lstm_confusion_matrix.png
    ├── cnn_lstm_roc.png
    ├── metrics.csv               ← machine-readable comparison table
    └── comparison_table.md       ← markdown table for paper / README
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on headless / CI environments
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.frame_dataset import get_frame_dataloaders
from datasets.sequence_dataset import get_sequence_dataloaders
from models.baselines.cnn_lstm import CNNLSTMBaseline
from models.baselines.resnet18_baseline import ResNet18Baseline
from models.baselines.xception_baseline import XceptionBaseline
from utils.checkpoint import load_checkpoint
from utils.logger import get_logger
from utils.metrics import compute_metrics, print_report
from utils.seed import set_seed

# ── Paths & constants ─────────────────────────────────────────────────────────

CHECKPOINT_DIR  = Path("checkpoints")
RESULTS_DIR     = Path("results") / "baselines"
LOG_DIR         = Path("logs")

FRAME_MODELS    = {"xception", "resnet18"}
SEQUENCE_MODELS = {"cnn_lstm"}
ALL_MODELS      = ["resnet18", "xception", "cnn_lstm"]   # evaluation order

MODEL_DISPLAY = {
    "resnet18": "ResNet-18",
    "xception": "Xception",
    "cnn_lstm": "CNN+LSTM",
}
MODEL_TYPE = {
    "resnet18": "Frame-based",
    "xception": "Frame-based",
    "cnn_lstm": "Video-based",
}


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate baseline deepfake detection models on the test split",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--model", type=str, choices=["xception", "resnet18", "cnn_lstm"],
        help="Single model to evaluate",
    )
    group.add_argument(
        "--all", action="store_true",
        help="Evaluate all three baselines and write comparison report",
    )
    p.add_argument("--batch_size",     type=int, default=16)
    p.add_argument("--num_workers",    type=int, default=0,
                   help="DataLoader workers (0 on Windows)")
    p.add_argument("--seed",           type=int, default=42)
    p.add_argument("--checkpoint_dir", type=str, default=str(CHECKPOINT_DIR),
                   help="Directory containing *_best.pth checkpoints")
    return p.parse_args()


# ── Model / DataLoader factories ──────────────────────────────────────────────

def _build_model(model_name: str) -> nn.Module:
    """Instantiate an untrained model (weights loaded separately)."""
    if model_name == "xception":
        return XceptionBaseline(pretrained=False)
    if model_name == "resnet18":
        return ResNet18Baseline(pretrained=False)
    if model_name == "cnn_lstm":
        return CNNLSTMBaseline(pretrained=False)
    raise ValueError(f"Unknown model: {model_name!r}")


def _get_test_loader(model_name: str, batch_size: int, num_workers: int) -> DataLoader:
    """Return only the test DataLoader for the given model type."""
    if model_name in FRAME_MODELS:
        _, _, test_loader = get_frame_dataloaders(
            batch_size=batch_size, num_workers=num_workers
        )
    else:
        _, _, test_loader = get_sequence_dataloaders(
            batch_size=batch_size, num_workers=num_workers
        )
    return test_loader


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def _run_inference(
    model:   nn.Module,
    loader:  DataLoader,
    device:  torch.device,
    use_amp: bool,
) -> Tuple[List[int], List[int], List[float]]:
    """
    Run full-dataset inference.

    Returns
    -------
    y_true : ground-truth labels
    y_pred : predicted labels (threshold 0.5)
    y_prob : predicted probability of class 1 (fake)
    """
    model.eval()
    y_true: List[int]   = []
    y_pred: List[int]   = []
    y_prob: List[float] = []

    for inputs, labels in tqdm(loader, desc="Inference", leave=False, dynamic_ncols=True):
        inputs = inputs.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(inputs)              # (B, 1)

        probs = torch.sigmoid(logits).squeeze(1).cpu().tolist()
        preds = [1 if p >= 0.5 else 0 for p in probs]

        y_true.extend(labels.tolist())
        y_pred.extend(preds)
        y_prob.extend(probs)

    return y_true, y_pred, y_prob


# ── Plot helpers ──────────────────────────────────────────────────────────────

def _save_confusion_matrix(
    y_true:     List[int],
    y_pred:     List[int],
    model_name: str,
    out_dir:    Path,
) -> None:
    cm   = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"{MODEL_DISPLAY.get(model_name, model_name)} — Confusion Matrix")
    plt.tight_layout()
    path = out_dir / f"{model_name}_confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def _save_roc_curve(
    y_true:     List[int],
    y_prob:     List[float],
    model_name: str,
    auroc:      float,
    out_dir:    Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="steelblue", label=f"AUC = {auroc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{MODEL_DISPLAY.get(model_name, model_name)} — ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / f"{model_name}_roc.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


# ── Report writers ────────────────────────────────────────────────────────────

def _save_metrics_csv(results: List[Dict], out_path: Path) -> None:
    """Write structured metrics to a CSV file."""
    fieldnames = [
        "Model", "Type", "Parameters",
        "Accuracy", "Precision", "Recall", "F1", "AUROC",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved metrics CSV: {out_path}")


def _save_markdown_table(results: List[Dict], out_path: Path) -> None:
    """Write a GitHub-flavoured Markdown comparison table."""
    header = (
        "| Model | Type | Parameters | Accuracy | Precision | Recall | F1 | AUROC |"
    )
    sep = (
        "| ----- | ---- | ---------- | -------- | --------- | ------ | -- | ----- |"
    )
    lines = [header, sep]

    for r in results:
        acc   = f"{r['Accuracy']:.4f}"  if isinstance(r["Accuracy"],  float) else r["Accuracy"]
        prec  = f"{r['Precision']:.4f}" if isinstance(r["Precision"], float) else r["Precision"]
        rec   = f"{r['Recall']:.4f}"    if isinstance(r["Recall"],    float) else r["Recall"]
        f1    = f"{r['F1']:.4f}"        if isinstance(r["F1"],        float) else r["F1"]
        auroc = f"{r['AUROC']:.4f}"     if isinstance(r["AUROC"],     float) else r["AUROC"]
        lines.append(
            f"| {r['Model']} | {r['Type']} | {r['Parameters']} "
            f"| {acc} | {prec} | {rec} | {f1} | {auroc} |"
        )

    # Placeholder row for the ISTVT model (filled in after ISTVT evaluation)
    lines.append("| ISTVT | Video Transformer | — | — | — | — | — | — |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved comparison table: {out_path}")


# ── Per-model evaluation ──────────────────────────────────────────────────────

def _evaluate_one(
    model_name:  str,
    ckpt_dir:    Path,
    batch_size:  int,
    num_workers: int,
    device:      torch.device,
    use_amp:     bool,
    logger,
) -> Optional[Dict]:
    """
    Load checkpoint, run inference, generate plots, return metrics dict.
    Returns None if the checkpoint is missing.
    """
    ckpt_path = ckpt_dir / f"{model_name}_best.pth"
    if not ckpt_path.exists():
        logger.warning("Checkpoint not found: %s — skipping %s", ckpt_path, model_name)
        return None

    # Build model and restore weights
    model = _build_model(model_name).to(device)
    load_checkpoint(ckpt_path, model, device=str(device))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Loaded %-10s  (%s parameters)", model_name, f"{n_params:,}")

    # Test DataLoader
    test_loader = _get_test_loader(model_name, batch_size, num_workers)

    # Inference
    y_true, y_pred, y_prob = _run_inference(model, test_loader, device, use_amp)
    metrics = compute_metrics(y_true, y_pred, y_prob)

    logger.info(
        "%-10s  acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f  auroc=%.4f",
        model_name,
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1"], metrics["auroc"],
    )
    print_report(y_true, y_pred, y_prob)

    # Diagnostic plots
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _save_confusion_matrix(y_true, y_pred, model_name, RESULTS_DIR)
    _save_roc_curve(y_true, y_prob, model_name, metrics["auroc"], RESULTS_DIR)

    return {
        "Model":      MODEL_DISPLAY.get(model_name, model_name),
        "Type":       MODEL_TYPE.get(model_name, "—"),
        "Parameters": f"{n_params:,}",
        "Accuracy":   metrics["accuracy"],
        "Precision":  metrics["precision"],
        "Recall":     metrics["recall"],
        "F1":         metrics["f1"],
        "AUROC":      metrics["auroc"],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    set_seed(args.seed)

    logger  = get_logger(name="baseline_eval", log_dir=str(LOG_DIR))
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    logger.info("Device: %s | Mixed Precision: %s", device, use_amp)

    ckpt_dir        = Path(args.checkpoint_dir)
    models_to_eval  = ALL_MODELS if args.all else [args.model]
    all_results: List[Dict] = []

    for model_name in models_to_eval:
        logger.info("--- Evaluating: %s ---", model_name.upper())
        result = _evaluate_one(
            model_name, ckpt_dir, args.batch_size, args.num_workers,
            device, use_amp, logger,
        )
        if result is not None:
            all_results.append(result)

    # Write comparison report when more than one model was evaluated
    if all_results and (args.all or len(all_results) > 0):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        _save_metrics_csv(all_results, RESULTS_DIR / "metrics.csv")
        _save_markdown_table(all_results, RESULTS_DIR / "comparison_table.md")

    logger.info("Evaluation complete. Results saved to: %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
