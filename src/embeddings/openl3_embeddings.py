"""
OpenL3 Embedding Extractor
===========================
Extracts 512-dimensional audio embeddings using the OpenL3 model,
which provides content-type-aware representations.

Functions:
    extract_openl3_embedding(file_path): Extract single file embedding.
    extract_batch(file_paths, desc): Batch extraction.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import librosa

logger = logging.getLogger(__name__)

ContentType = Literal["music", "env"]
EmbeddingSize = Literal[512, 6144]


def extract_openl3_embedding(
    file_path: str | Path,
    content_type: ContentType = "env",
    embedding_size: EmbeddingSize = 512,
    hop_size: float = 0.1,
    target_sr: int = 22_050,
) -> np.ndarray:
    """
    Extract a mean OpenL3 embedding for a single audio file.

    Args:
        file_path: Path to audio file.
        content_type: 'env' for environmental sounds, 'music' for music.
        embedding_size: 512 (default) or 6144 (larger, higher capacity).
        hop_size: Hop size in seconds between analysis frames.
        target_sr: Resample to this rate before extraction.

    Returns:
        1D numpy array of shape (embedding_size,) — time-averaged embedding.
    """
    try:
        import openl3
    except ImportError as e:
        raise ImportError(
            "openl3 is required. Install with: pip install openl3"
        ) from e

    audio, sr = librosa.load(str(file_path), sr=target_sr, mono=True)
    emb, _ = openl3.get_audio_embedding(
        audio,
        sr,
        content_type=content_type,
        embedding_size=embedding_size,
        hop_size=hop_size,
        verbose=False,
    )
    return np.mean(emb, axis=0)  # time-average across frames


def extract_batch(
    file_paths: Sequence[str | Path],
    content_type: ContentType = "env",
    embedding_size: EmbeddingSize = 512,
    desc: str = "Extracting OpenL3 embeddings",
) -> np.ndarray:
    """
    Batch-extract OpenL3 embeddings for a list of audio files.

    Args:
        file_paths: Iterable of audio file paths.
        content_type: 'env' or 'music'.
        embedding_size: Output embedding dimension.
        desc: Progress bar description.

    Returns:
        2D numpy array of shape (N, embedding_size).
    """
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kw: x  # noqa: E731

    embeddings = []
    errors = 0
    for fp in tqdm(file_paths, desc=desc):
        try:
            emb = extract_openl3_embedding(fp, content_type, embedding_size)
            embeddings.append(emb)
        except Exception as exc:
            logger.warning("OpenL3 failed for %s: %s", fp, exc)
            embeddings.append(np.zeros(embedding_size, dtype=np.float32))
            errors += 1

    if errors:
        logger.warning("%d files failed during OpenL3 batch extraction.", errors)
    return np.array(embeddings, dtype=np.float32)
