"""
YAMNet Embedding Extractor
===========================
Extracts 1024-dimensional YAMNet embeddings from audio files using
the Google YAMNet model loaded from TensorFlow Hub.

Classes:
    YAMNetExtractor: Singleton wrapper around the TF Hub model.

Functions:
    extract_yamnet_embedding(file_path): Extract mean embedding for a file.
    extract_batch(file_paths, desc): Extract embeddings for a list of files.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
import librosa

logger = logging.getLogger(__name__)


class YAMNetExtractor:
    """Lazily loads YAMNet from TF Hub and exposes embedding extraction."""

    _instance: "YAMNetExtractor | None" = None
    _model = None

    def __new__(cls) -> "YAMNetExtractor":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load_model(self):
        if self._model is None:
            try:
                import tensorflow_hub as hub
                from config import YAMNET_MODEL_URL
                logger.info("Loading YAMNet from TF Hub (first call only)...")
                self._model = hub.load(YAMNET_MODEL_URL)
                logger.info("YAMNet loaded successfully.")
            except ImportError as e:
                raise ImportError(
                    "tensorflow and tensorflow-hub are required for YAMNet. "
                    "Install with: pip install tensorflow tensorflow-hub"
                ) from e

    def extract(self, file_path: str | Path, target_sr: int = 16_000) -> np.ndarray:
        """
        Extract mean YAMNet embedding for a single audio file.

        Args:
            file_path: Path to .wav or .opus audio file.
            target_sr: Target sample rate (YAMNet requires 16 kHz).

        Returns:
            1D numpy array of shape (1024,) — mean embedding across frames.
        """
        self._load_model()
        waveform, sr = sf.read(str(file_path))
        waveform = waveform.astype(np.float32)

        # Downmix to mono if stereo
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)

        # Resample to 16 kHz if needed
        if sr != target_sr:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

        _, embeddings, _ = self._model(waveform)
        return np.mean(embeddings.numpy(), axis=0)  # shape: (1024,)

    def extract_batch(
        self,
        file_paths: Sequence[str | Path],
        desc: str = "YAMNet",
    ) -> np.ndarray:
        """
        Extract embeddings for a batch of audio files.

        Args:
            file_paths: List of audio file paths.
            desc: Description for progress bar.

        Returns:
            2D numpy array of shape (N, 1024).
        """
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = lambda x, **kw: x  # noqa: E731

        embeddings = []
        errors = 0
        for fp in tqdm(file_paths, desc=desc):
            try:
                emb = self.extract(fp)
                embeddings.append(emb)
            except Exception as exc:
                logger.warning("Failed to extract %s: %s", fp, exc)
                embeddings.append(np.zeros(1024, dtype=np.float32))
                errors += 1

        if errors:
            logger.warning("%d files failed during batch extraction.", errors)
        return np.array(embeddings, dtype=np.float32)


# Module-level convenience instance
_extractor = YAMNetExtractor()


def extract_yamnet_embedding(file_path: str | Path) -> np.ndarray:
    """Convenience wrapper — extract a single YAMNet embedding."""
    return _extractor.extract(file_path)


def extract_batch(
    file_paths: Sequence[str | Path],
    desc: str = "Extracting YAMNet embeddings",
) -> np.ndarray:
    """Convenience wrapper — extract embeddings for a list of files."""
    return _extractor.extract_batch(file_paths, desc=desc)
