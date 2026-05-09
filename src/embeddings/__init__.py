"""Embedding extractors: YAMNet and OpenL3."""
from .yamnet_embeddings import extract_yamnet_embedding, extract_batch as yamnet_batch
from .openl3_embeddings import extract_openl3_embedding, extract_batch as openl3_batch

__all__ = [
    "extract_yamnet_embedding",
    "yamnet_batch",
    "extract_openl3_embedding",
    "openl3_batch",
]
