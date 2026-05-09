"""
Visualization Utilities
========================
Standardized plotting for audio ML results:
- Confusion matrices (seaborn heatmap)
- Training curves
- t-SNE embedding plots
- Per-class bar charts
- Mel spectrogram visualization
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# Use a consistent, publication-quality style
plt.rcParams.update({
    "figure.dpi": 120,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
    figsize: tuple = (8, 6),
) -> plt.Figure:
    """Plot a normalized confusion matrix as a seaborn heatmap."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), bbox_inches="tight")
        logger.info("Confusion matrix saved → %s", save_path)
    return fig


def plot_training_history(
    history,
    title: str = "Training History",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Keras training/validation accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, metric, ylabel in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"],
    ):
        ax.plot(history.history[metric[0]], label="Train", linewidth=2)
        ax.plot(history.history[metric[1]], label="Validation", linewidth=2, linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.set_title(f"{ylabel} Curve")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), bbox_inches="tight")
        logger.info("Training history plot saved → %s", save_path)
    return fig


def plot_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    title: str = "t-SNE Embedding Space",
    save_path: str | Path | None = None,
    random_state: int = 42,
) -> plt.Figure:
    """2D t-SNE scatter plot of embeddings coloured by class label."""
    from sklearn.manifold import TSNE

    logger.info("Running t-SNE on %d samples...", len(embeddings))
    tsne = TSNE(n_components=2, random_state=random_state, perplexity=30, n_iter=1000)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab10", n_colors=len(class_names))
    for i, cls in enumerate(class_names):
        mask = labels == i
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=[palette[i]], label=cls, alpha=0.7, s=40, edgecolors="none",
        )
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), bbox_inches="tight")
        logger.info("t-SNE plot saved → %s", save_path)
    return fig


def plot_per_class_metrics(
    class_names: list[str],
    precision: Sequence[float],
    recall: Sequence[float],
    f1: Sequence[float],
    title: str = "Per-Class Metrics",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Grouped bar chart of precision, recall, F1 per class."""
    import pandas as pd

    df = pd.DataFrame({
        "Class": class_names,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
    })
    df_melt = df.melt(id_vars="Class", var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 1.5), 5))
    colors = sns.color_palette("Set2", 3)
    for i, (metric, color) in enumerate(zip(["Precision", "Recall", "F1-Score"], colors)):
        subset = df_melt[df_melt["Metric"] == metric]
        x = np.arange(len(class_names)) + i * 0.25
        ax.bar(x, subset["Score"].values, width=0.23, label=metric, color=color)

    ax.set_xticks(np.arange(len(class_names)) + 0.25)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), bbox_inches="tight")
        logger.info("Per-class metrics plot saved → %s", save_path)
    return fig


def plot_mel_spectrogram(
    log_mel: np.ndarray,
    sr: int,
    hop_length: int = 512,
    title: str = "Log-Mel Spectrogram",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Visualize a log-mel spectrogram."""
    import librosa.display

    fig, ax = plt.subplots(figsize=(8, 4))
    librosa.display.specshow(
        log_mel, sr=sr, hop_length=hop_length,
        x_axis="time", y_axis="mel", ax=ax, cmap="magma",
    )
    plt.colorbar(ax.collections[0], ax=ax, format="%+2.0f dB")
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), bbox_inches="tight")
        logger.info("Spectrogram saved → %s", save_path)
    return fig
