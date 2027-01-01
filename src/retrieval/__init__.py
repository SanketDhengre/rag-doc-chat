"""Retrieval layer: embeddings, caching, vector stores, BM25, hybrid RRF, and reranking."""

from .bm25_store import BM25Index, tokenize_for_bm25
from .embeddings import (
    CachedEmbeddingProvider,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    OpenAIEmbeddingProvider,
    get_embedding_provider,
)
from .hybrid import HybridRetriever, reciprocal_rank_fusion
from .reranker import CrossEncoderReranker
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
    "BM25Index",
    "tokenize_for_bm25",
    "reciprocal_rank_fusion",
    "HybridRetriever",
    "CrossEncoderReranker",
]
