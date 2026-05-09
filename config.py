"""
CampusSound — Central Configuration
=====================================
All paths are resolved relative to the repo root using environment variables.
Works identically on Windows, Linux, and Google Colab.

Usage:
    from config import CAMPUS_AUDIO_DIR, SR, N_MELS
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("campus_sound")

# ── Repository Root ───────────────────────────────────────────────────────────
# Set REPO_ROOT env-var to override (useful in Colab or CI).
REPO_ROOT = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent))

# ── Data Paths ────────────────────────────────────────────────────────────────
DATA_ROOT = REPO_ROOT / "data"
CAMPUS_METADATA = DATA_ROOT / "metadata" / "campus_annotations.csv"
CAMPUS_AUDIO_DIR = DATA_ROOT / "campus_sample"
ESC50_DIR = DATA_ROOT / "esc50"
ESC50_METADATA = ESC50_DIR / "meta" / "esc50.csv"

# External datasets (downloaded separately — not in git)
URBAN_AUDIO_DIR = DATA_ROOT / "raw" / "UrbanSound8K"
URBAN_METADATA = DATA_ROOT / "metadata" / "UrbanSound8K.csv"

# ── Output Paths ──────────────────────────────────────────────────────────────
OUTPUTS_ROOT = REPO_ROOT / "outputs"
MODELS_DIR = OUTPUTS_ROOT / "models"
FEATURES_DIR = OUTPUTS_ROOT / "features"
RESULTS_DIR = REPO_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
METRICS_DIR = RESULTS_DIR / "metrics"

# Auto-create output dirs so scripts don't fail on first run
for _dir in [MODELS_DIR, FEATURES_DIR, GRAPHS_DIR, CONFUSION_DIR, METRICS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── Audio Hyperparameters ─────────────────────────────────────────────────────
SR: int = 16_000           # Sample rate (Hz) — 16 kHz is YAMNet standard
DURATION: float = 4.0      # Clip duration in seconds
N_MELS: int = 128          # Number of mel filterbanks
N_FFT: int = 2_048         # FFT window size
HOP_LENGTH: int = 512      # STFT hop length
N_MFCC: int = 40           # Number of MFCC coefficients
MAX_LEN: int = 128         # Max spectrogram time frames (pad/trim to this)
FMIN: float = 20.0         # Min frequency for mel filterbank
FMAX: float = SR / 2       # Max frequency (Nyquist)

# ── Model Hyperparameters ─────────────────────────────────────────────────────
BATCH_SIZE: int = 32
EPOCHS: int = 30
LEARNING_RATE: float = 1e-3
DROPOUT_RATE: float = 0.3
CNN_FILTERS: list[int] = [32, 64, 128]

# ── Dataset Config ────────────────────────────────────────────────────────────
# Shared sound classes across datasets
SHARED_CLASSES: list[str] = [
    "car_horn",
    "engine_idling",
    "chatter",
    "street_music",
    "background",
    "siren",
]

# Campus-specific classes
CAMPUS_CLASSES: list[str] = [
    "car_horn",
    "engine_idling",
    "chatter",
    "street_music",
    "background",
]

# YAMNet model handle
YAMNET_MODEL_URL: str = "https://tfhub.dev/google/yamnet/1"

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED: int = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    logger.debug("PyTorch seed set.")
except ImportError:
    pass
try:
    import tensorflow as tf
    tf.random.set_seed(SEED)
    logger.debug("TensorFlow seed set.")
except ImportError:
    pass

logger.info(
    "Config loaded | SR=%d | N_MELS=%d | DURATION=%.1fs | SEED=%d",
    SR, N_MELS, DURATION, SEED,
)
