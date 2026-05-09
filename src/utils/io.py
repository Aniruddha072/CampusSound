"""
I/O Utilities
==============
File I/O helpers for audio paths, CSVs, and feature caching.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_campus_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Load campus annotation CSV and return as DataFrame."""
    df = pd.read_csv(str(csv_path))
    logger.info("Loaded campus metadata: %d rows from %s", len(df), csv_path)
    return df


def get_audio_paths(df: pd.DataFrame, audio_dir: str | Path, path_col: str = "matched_path") -> list[Path]:
    """
    Resolve audio file paths from a metadata DataFrame.

    Args:
        df: Metadata DataFrame with path column.
        audio_dir: Base directory for audio files.
        path_col: Column containing relative file paths.

    Returns:
        List of resolved Path objects.
    """
    audio_dir = Path(audio_dir)
    paths = [audio_dir / p for p in df[path_col]]
    missing = [p for p in paths if not p.exists()]
    if missing:
        logger.warning("%d audio files not found on disk.", len(missing))
    return paths


def cache_features(features: np.ndarray, labels: np.ndarray, path: str | Path) -> None:
    """Save extracted features to a pickle cache for fast reloading."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"features": features, "labels": labels}, f)
    logger.info("Features cached → %s (%.1f MB)", path, path.stat().st_size / 1e6)


def load_feature_cache(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a feature cache. Returns (features, labels)."""
    with open(str(path), "rb") as f:
        data = pickle.load(f)
    logger.info("Feature cache loaded ← %s", path)
    return data["features"], data["labels"]


def feature_cache_exists(path: str | Path) -> bool:
    """Check whether a feature cache file exists."""
    return Path(path).exists()
