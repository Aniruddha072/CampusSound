"""Unit tests for evaluation metrics module."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


CLASS_NAMES = ["car_horn", "chatter", "background"]


def make_predictions(n: int = 60, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, len(CLASS_NAMES), n)
    # Imperfect predictions: 70% correct
    y_pred = y_true.copy()
    flip_idx = rng.choice(n, size=n // 3, replace=False)
    y_pred[flip_idx] = rng.integers(0, len(CLASS_NAMES), len(flip_idx))
    return y_true, y_pred


def test_compute_metrics_keys():
    """compute_metrics should return all required keys."""
    from src.evaluation.metrics import compute_metrics
    y_true, y_pred = make_predictions()
    m = compute_metrics(y_true, y_pred, CLASS_NAMES)
    for key in ["accuracy", "macro_f1", "confusion_matrix", "class_names"]:
        assert key in m, f"Missing key: {key}"


def test_compute_metrics_accuracy_range():
    """Accuracy should be between 0 and 1."""
    from src.evaluation.metrics import compute_metrics
    y_true, y_pred = make_predictions()
    m = compute_metrics(y_true, y_pred, CLASS_NAMES)
    assert 0.0 <= m["accuracy"] <= 1.0


def test_confusion_matrix_shape():
    """Confusion matrix should be (n_classes, n_classes)."""
    from src.evaluation.metrics import compute_metrics
    y_true, y_pred = make_predictions()
    m = compute_metrics(y_true, y_pred, CLASS_NAMES)
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (len(CLASS_NAMES), len(CLASS_NAMES))


def test_metrics_to_dataframe():
    """metrics_to_dataframe should return a DataFrame with correct columns."""
    from src.evaluation.metrics import compute_metrics, metrics_to_dataframe
    y_true, y_pred = make_predictions()
    m = compute_metrics(y_true, y_pred, CLASS_NAMES)
    df = metrics_to_dataframe(m)
    assert list(df.columns) == ["Class", "Precision", "Recall", "F1-Score", "Support"]
    assert len(df) == len(CLASS_NAMES)
