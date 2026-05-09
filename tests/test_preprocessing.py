"""Unit tests for audio preprocessing module."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_sine_wave(sr: int = 16_000, duration: float = 2.0, freq: float = 440.0) -> np.ndarray:
    """Generate a sine wave for testing."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_pad_or_trim_pads():
    """Waveform shorter than target_length should be zero-padded."""
    from src.preprocessing.audio import pad_or_trim
    wave = np.ones(8_000)
    result = pad_or_trim(wave, 16_000)
    assert result.shape == (16_000,)
    assert result[8_000:].sum() == 0.0


def test_pad_or_trim_trims():
    """Waveform longer than target_length should be trimmed."""
    from src.preprocessing.audio import pad_or_trim
    wave = np.ones(24_000)
    result = pad_or_trim(wave, 16_000)
    assert result.shape == (16_000,)


def test_extract_mfcc_shape():
    """MFCC output should be (2 * n_mfcc,)."""
    from src.preprocessing.audio import extract_mfcc
    wave = make_sine_wave()
    mfcc = extract_mfcc(wave, sr=16_000, n_mfcc=40)
    assert mfcc.shape == (80,), f"Expected (80,), got {mfcc.shape}"


def test_extract_log_mel_shape():
    """Log-mel output should be (n_mels, max_len)."""
    from src.preprocessing.audio import extract_log_mel
    wave = make_sine_wave(duration=4.0)
    mel = extract_log_mel(wave, sr=16_000, n_mels=128, max_len=128)
    assert mel.shape == (128, 128), f"Expected (128, 128), got {mel.shape}"


def test_normalize_waveform():
    """Normalized waveform should have max absolute value ≤ 1."""
    from src.preprocessing.audio import normalize_waveform
    wave = np.array([0.5, -2.0, 1.0])
    norm = normalize_waveform(wave)
    assert np.abs(norm).max() <= 1.0 + 1e-6
