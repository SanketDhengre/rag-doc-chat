"""
Hybrid Search via Reciprocal Rank Fusion (RRF)
----------------------------------------------
Why RRF beats averaging raw scores:
  - Dense cosine similarity scores live in [-1, 1] (usually ~0.4 to 0.9).
  - BM25 keyword scores are unbounded [0, inf) (often 0.5 to 12+).
  If you naively add them, BM25 dominates everything!

RRF ignores raw scales and fuses by RANK instead:
    RRF_score(doc) = sum( 1 / (k + rank_i(doc)) )   for each retriever i
where rank is 1-indexed (1st place = 1) and k = 60 is a smoothing constant.
A chunk ranked high by BOTH Vector and BM25 floats straight to the top.
"""

from __future__ import annotations

import numpy as np

from src.retrieval.bm25_store import BM25Index
from src.retrieval.vector_store import NumpyVectorStore, SearchResult


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    k: int = 60,
    top_k: int = 10,
    weights: list[float] | None = None,
) -> list[SearchResult]:
    """Fuse multiple ranked `SearchResult` lists using weighted RRF."""
    if not ranked_lists:
        return []

    w_list = weights if weights is not None else [1.0] * len(ranked_lists)
    if len(w_list) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    rrf_scores: dict[str, float] = {}
    best_obj: dict[str, SearchResult] = {}

    for weight, results in zip(w_list, ranked_lists):
        for rank, res in enumerate(results, start=1):
            rrf_scores[res.chunk_id] = rrf_scores.get(res.chunk_id, 0.0) + (
                weight / (k + rank)
            )
            if res.chunk_id not in best_obj:
                best_obj[res.chunk_id] = res

    ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

    fused: list[SearchResult] = []
    for chunk_id, score in ordered[:top_k]:
        item = best_obj[chunk_id]
        fused.append(
            SearchResult(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                workspace_id=item.workspace_id,
                filename=item.filename,
                page_number=item.page_number,
                text=item.text,
                score=float(score),
                metadata={**item.metadata, "retriever": "hybrid_rrf"},
            )
        )
    return fused


class HybridRetriever:
    """Combines dense vector search (`NumpyVectorStore`) + sparse keyword search (`BM25Index`)."""

    def __init__(
        self,
        vector_store: NumpyVectorStore,
        bm25_index: BM25Index | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.bm25 = bm25_index or BM25Index()
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        query_embedding: np.ndarray,
        workspace_id: str = "default",
        top_k: int = 5,
        candidate_k: int = 20,
        vector_threshold: float = 0.0,
        doc_ids: list[str] | None = None,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> tuple[list[SearchResult], dict[str, list[SearchResult]]]:
        """
        Run dense + sparse retrieval, fuse with RRF, and return:
          `(fused_results, {"vector": dense_hits, "bm25": sparse_hits})`
        """
        dense_hits = self.vector_store.search(
            query_embedding=query_embedding,
            workspace_id=workspace_id,
            top_k=candidate_k,
            similarity_threshold=vector_threshold,
            doc_ids=doc_ids,
        )
        sparse_hits = self.bm25.search(
            query=query,
            records=self.vector_store._records,
            workspace_id=workspace_id,
            top_k=candidate_k,
            doc_ids=doc_ids,
        )
        fused = reciprocal_rank_fusion(
            [dense_hits, sparse_hits],
            k=self.rrf_k,
            top_k=top_k,
            weights=[vector_weight, bm25_weight],
        )
        return fused, {"vector": dense_hits, "bm25": sparse_hits}
