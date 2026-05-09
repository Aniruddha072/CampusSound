"""
Audio Preprocessing Pipeline
==============================
Handles loading, resampling, padding/trimming, normalization,
and data augmentation for audio classification tasks.
"""
from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from audiomentations import AddGaussianNoise, Compose, PitchShift, Shift, TimeStretch

logger = logging.getLogger(__name__)

# ── Augmentation Pipeline ─────────────────────────────────────────────────────
AUGMENT = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
    TimeStretch(min_rate=0.8, max_rate=1.25, p=0.3),
    PitchShift(min_semitones=-2, max_semitones=2, p=0.3),
    Shift(min_shift=-0.5, max_shift=0.5, p=0.3),
])


def load_audio(
    file_path: str | Path,
    target_sr: int = 16_000,
    duration: float | None = 4.0,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Load an audio file and resample to target_sr.

    Args:
        file_path: Path to audio (.wav, .opus, .mp3, etc.)
        target_sr: Target sample rate. None keeps original.
        duration: Clip duration in seconds. None keeps full file.
        mono: Convert to mono if True.

    Returns:
        Tuple of (waveform np.ndarray, sample_rate int).
    """
    try:
        y, sr = librosa.load(
            str(file_path),
            sr=target_sr,
            duration=duration,
            mono=mono,
        )
    except Exception as exc:
        logger.error("Failed to load %s: %s", file_path, exc)
        raise
    return y, sr


def pad_or_trim(
    waveform: np.ndarray,
    target_length: int,
) -> np.ndarray:
    """
    Pad with zeros or trim waveform to exactly target_length samples.

    Args:
        waveform: 1D audio signal.
        target_length: Desired number of samples.

    Returns:
        Waveform of shape (target_length,).
    """
    if len(waveform) < target_length:
        pad = target_length - len(waveform)
        return np.pad(waveform, (0, pad), mode="constant")
    return waveform[:target_length]


def extract_mfcc(
    waveform: np.ndarray,
    sr: int,
    n_mfcc: int = 40,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """
    Extract concatenated MFCC mean + std features.

    Returns:
        1D array of shape (2 * n_mfcc,).
    """
    mfcc = librosa.feature.mfcc(
        y=waveform, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def extract_log_mel(
    waveform: np.ndarray,
    sr: int,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    max_len: int = 128,
    augment: bool = False,
) -> np.ndarray:
    """
    Extract a log-mel spectrogram, padded/trimmed to (n_mels, max_len).

    Args:
        augment: Apply audiomentations augmentation pipeline.

    Returns:
        2D array of shape (n_mels, max_len).
    """
    if augment:
        waveform = AUGMENT(samples=waveform.astype(np.float32), sample_rate=sr)

    mel = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Pad or trim time axis to max_len
    if log_mel.shape[1] < max_len:
        pad = max_len - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad)), mode="constant")
    else:
        log_mel = log_mel[:, :max_len]

    return log_mel


def normalize_waveform(waveform: np.ndarray) -> np.ndarray:
    """Peak-normalize a waveform to [-1, 1]."""
    peak = np.abs(waveform).max()
    return waveform / (peak + 1e-8)
