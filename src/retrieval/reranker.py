"""
Cross-Encoder Reranker (Stage 2 High-Precision Scoring)
-------------------------------------------------------
Bi-Encoder (Phase 2 Vector Search) vs. Cross-Encoder (Phase 5 Reranker):
  - Bi-Encoder encodes `query` and `chunk` SEPARATELY into vectors.
    Fast (great for searching 1,000,000 chunks -> top-20 = high RECALL),
    but query words never directly attend to chunk words.
  - Cross-Encoder feeds `[query, chunk]` TOGETHER into a Transformer so every
    query token attends to every chunk token.
    Slower (can't run over millions of chunks), so we run it ONLY on the
    top-20 candidates -> top-5 = high PRECISION!

Optional dependency:
  pip install sentence-transformers
"""

from __future__ import annotations

import math

from src.retrieval.vector_store import SearchResult

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _sigmoid(x: float) -> float:
    """Map raw Cross-Encoder logits to (0, 1) for readability."""
    return 1.0 / (1.0 + math.exp(-max(min(x, 20.0), -20.0)))


class CrossEncoderReranker:
    """Lazy-loading wrapper around sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "Cross-Encoder reranking requires sentence-transformers. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        if not candidates:
            return []

        model = self._load()
        pairs = [(query, c.text) for c in candidates]
        raw_scores = model.predict(pairs)

        scored = sorted(
            zip(raw_scores, candidates),
            key=lambda item: float(item[0]),
            reverse=True,
        )

        reranked: list[SearchResult] = []
        for raw_score, item in scored[:top_k]:
            logit = float(raw_score)
            reranked.append(
                SearchResult(
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    workspace_id=item.workspace_id,
                    filename=item.filename,
                    page_number=item.page_number,
                    text=item.text,
                    score=_sigmoid(logit),
                    metadata={
                        **item.metadata,
                        "retriever": "hybrid_rerank",
                        "raw_logit": round(logit, 4),
                        "prev_score": round(item.score, 4),
                    },
                )
            )
        return reranked
