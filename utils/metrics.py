"""
utils/metrics.py — sklearn-backed evaluation metrics for binary deepfake detection.

All functions accept plain Python lists or NumPy arrays.
"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: List[float],
) -> Dict[str, float]:
    """
    Compute binary classification metrics.

    Parameters
    ----------
    y_true : list[int]    Ground-truth labels  (0=Real, 1=Fake).
    y_pred : list[int]    Predicted labels     (0=Real, 1=Fake).
    y_prob : list[float]  Predicted probability of class 1 (Fake).

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, auroc
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc":     float(roc_auc_score(y_true, y_prob)),
    }


def print_report(
    y_true: List[int],
    y_pred: List[int],
    y_prob: List[float],
) -> None:
    """Print a full evaluation report including confusion matrix."""
    metrics = compute_metrics(y_true, y_pred, y_prob)

    SEP = "=" * 52
    print(SEP)
    print("Evaluation Metrics")
    print(SEP)
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print(SEP)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Real", "Fake"]))
    print("Confusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
    print(SEP)
