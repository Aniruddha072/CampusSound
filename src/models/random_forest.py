"""
Random Forest Classifier for Audio Features
=============================================
Trains and evaluates a Random Forest on MFCC or embedding features.
Supports cross-dataset evaluation with configurable class weights.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

logger = logging.getLogger(__name__)


def build_random_forest(
    n_estimators: int = 200,
    max_depth: int | None = None,
    random_state: int = 42,
    n_jobs: int = -1,
    class_weight: str | dict | None = "balanced",
) -> RandomForestClassifier:
    """
    Build a Random Forest classifier.

    Args:
        n_estimators: Number of decision trees.
        max_depth: Max depth of each tree (None = grow until pure).
        random_state: Reproducibility seed.
        n_jobs: Parallel jobs (-1 = all CPUs).
        class_weight: 'balanced' handles imbalanced datasets automatically.

    Returns:
        Unfitted RandomForestClassifier.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
        class_weight=class_weight,
    )


def train_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    model: RandomForestClassifier | None = None,
) -> tuple[RandomForestClassifier, dict]:
    """
    Train a Random Forest and return predictions + metrics.

    Args:
        X_train, y_train: Training features and labels.
        X_test, y_test: Test features and labels.
        class_names: Human-readable class labels.
        model: Pre-built model instance. If None, uses defaults.

    Returns:
        Tuple of (fitted_model, metrics_dict).
    """
    if model is None:
        model = build_random_forest()

    logger.info("Training Random Forest (%d samples, %d features)...",
                len(X_train), X_train.shape[1])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = (y_pred == y_test).mean()

    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    logger.info("RF Accuracy: %.4f", acc)
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=class_names))

    metrics = {
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_test": y_test,
    }
    return model, metrics


def cross_validate(
    model: RandomForestClassifier,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
) -> dict:
    """
    Run k-fold cross-validation.

    Returns:
        Dict with mean and std accuracy.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    result = {"cv_mean": scores.mean(), "cv_std": scores.std(), "cv_scores": scores}
    logger.info("CV Accuracy: %.4f ± %.4f", scores.mean(), scores.std())
    return result


def save_model(model: RandomForestClassifier, path: str | Path) -> None:
    """Persist model to disk as a pickle file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved → %s", path)


def load_model(path: str | Path) -> RandomForestClassifier:
    """Load a persisted Random Forest model."""
    with open(str(path), "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded ← %s", path)
    return model
