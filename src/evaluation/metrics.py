"""
Evaluation Metrics
===================
Standardized metric computation for audio classification tasks.
Handles multi-class accuracy, per-class metrics, confusion matrices,
and ROC-AUC for cross-dataset evaluation scenarios.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str = "Model",
) -> dict:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        class_names: Human-readable class labels.
        model_name: Used for logging.

    Returns:
        Dict with accuracy, per-class P/R/F1, confusion matrix, macro F1.
    """
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    logger.info("[%s] Accuracy: %.4f | Macro F1: %.4f", model_name, acc, macro_f1)
    logger.info("\n%s", classification_report(y_true, y_pred, target_names=class_names))

    return {
        "model": model_name,
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "class_names": class_names,
    }


def compute_roc_auc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
) -> dict:
    """
    Compute per-class ROC-AUC (one-vs-rest).

    Args:
        y_true: Integer labels.
        y_proba: Probability matrix of shape (N, num_classes).
        class_names: Class labels.

    Returns:
        Dict mapping class name to (fpr, tpr, auc_score).
    """
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    roc_data = {}
    for i, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        auc_score = auc(fpr, tpr)
        roc_data[cls] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc_score)}
        logger.info("AUC [%s]: %.4f", cls, auc_score)
    return roc_data


def save_metrics(metrics: dict, path: str | Path) -> None:
    """Save metrics dict to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Convert numpy types for JSON serialization
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Metrics saved → %s", path)


def metrics_to_dataframe(metrics: dict) -> pd.DataFrame:
    """
    Convert per-class metrics to a pandas DataFrame for display.

    Returns:
        DataFrame with columns: Class, Precision, Recall, F1-Score, Support.
    """
    return pd.DataFrame({
        "Class": metrics["class_names"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1-Score": metrics["f1"],
        "Support": metrics["support"],
    }).round(4)
