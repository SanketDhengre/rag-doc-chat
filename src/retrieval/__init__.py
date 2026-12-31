"""Retrieval layer: pluggable embedding providers, disk cache, and vector stores."""

from .embeddings import (
    CachedEmbeddingProvider,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    OpenAIEmbeddingProvider,
    get_embedding_provider,
)
from .vector_store import (
    LanceDBVectorStore,
    NumpyVectorStore,
    SearchResult,
    VectorStore,
)

__all__ = [
    "EmbeddingProvider",
    "GeminiEmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "CachedEmbeddingProvider",
    "get_embedding_provider",
    "SearchResult",
    "VectorStore",
    "NumpyVectorStore",
    "LanceDBVectorStore",
]
