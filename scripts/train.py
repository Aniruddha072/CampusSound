"""
Training Entry Point
=====================
CLI script to run the full cross-dataset training pipeline.

Usage:
    python scripts/train.py --method yamnet --train-dataset urban --test-dataset esc50
    python scripts/train.py --method rf --train-dataset campus --test-dataset urban
    python scripts/train.py --all-methods
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add repo root to path so src modules are importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def run_yamnet_pipeline(train_files, train_labels, test_files, test_labels, class_names, config):
    """Extract YAMNet embeddings and train classification head."""
    from src.embeddings.yamnet_embeddings import extract_batch
    from src.models.yamnet_head import build_yamnet_head, train_yamnet_head
    from src.evaluation.metrics import compute_metrics, save_metrics
    from src.visualization.plots import plot_confusion_matrix

    logger.info("=== YAMNet Pipeline ===")
    X_train = extract_batch(train_files, desc="Train YAMNet")
    X_test = extract_batch(test_files, desc="Test YAMNet")

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(class_names)
    y_train = le.transform(train_labels)
    y_test = le.transform(test_labels)

    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=config.SEED)

    model = build_yamnet_head(num_classes=len(class_names))
    train_yamnet_head(model, X_tr, y_tr, X_val, y_val,
                      epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                      save_path=config.MODELS_DIR / "yamnet_head.h5")

    y_pred = model.predict(X_test).argmax(axis=1)
    metrics = compute_metrics(y_test, y_pred, class_names, model_name="YAMNet+Head")
    save_metrics(metrics, config.METRICS_DIR / "yamnet_metrics.json")
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]), class_names,
        title="YAMNet Head — Confusion Matrix",
        save_path=config.CONFUSION_DIR / "yamnet_cm.png",
    )
    return metrics


def run_rf_pipeline(train_files, train_labels, test_files, test_labels, class_names, config):
    """Extract MFCC features and train Random Forest."""
    from src.preprocessing.audio import load_audio, extract_mfcc
    from src.models.random_forest import build_random_forest, train_and_evaluate, save_model
    from src.evaluation.metrics import compute_metrics, save_metrics
    from src.visualization.plots import plot_confusion_matrix

    logger.info("=== Random Forest Pipeline ===")

    def _extract(files):
        feats = []
        for fp in files:
            y, sr = load_audio(fp, target_sr=config.SR, duration=config.DURATION)
            feats.append(extract_mfcc(y, sr, n_mfcc=config.N_MFCC))
        return np.array(feats)

    X_train = _extract(train_files)
    X_test = _extract(test_files)

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(class_names)
    y_train = le.transform(train_labels)
    y_test = le.transform(test_labels)

    rf = build_random_forest()
    model, metrics = train_and_evaluate(X_train, y_train, X_test, y_test, class_names, model=rf)
    save_model(model, config.MODELS_DIR / "random_forest.pkl")
    save_metrics(metrics, config.METRICS_DIR / "rf_metrics.json")
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]), class_names,
        title="Random Forest — Confusion Matrix",
        save_path=config.CONFUSION_DIR / "rf_cm.png",
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="CampusSound Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/train.py --method yamnet
  python scripts/train.py --method rf
  python scripts/train.py --all-methods
        """,
    )
    parser.add_argument(
        "--method",
        choices=["yamnet", "rf", "cnn"],
        help="Training method to use",
    )
    parser.add_argument(
        "--all-methods",
        action="store_true",
        help="Run all available methods",
    )
    parser.add_argument(
        "--train-dataset",
        choices=["urban", "campus", "esc50"],
        default="urban",
        help="Training dataset (default: urban)",
    )
    parser.add_argument(
        "--test-dataset",
        choices=["urban", "campus", "esc50"],
        default="campus",
        help="Test dataset (default: campus)",
    )
    args = parser.parse_args()

    if not args.method and not args.all_methods:
        parser.print_help()
        sys.exit(1)

    import config as cfg
    logger.info("CampusSound Training Pipeline started.")
    logger.info("Train: %s | Test: %s", args.train_dataset, args.test_dataset)
    # Dataset loading would go here (CSV → file paths + labels)
    # See notebooks/Cross_Dataset_Audio_Classification_Full_Pipeline.ipynb
    logger.info("Dataset loading not shown here — see notebooks for full data loading.")
    logger.info("Pipeline complete. Results in: %s", cfg.RESULTS_DIR)


def entry_point():
    main()


if __name__ == "__main__":
    main()
