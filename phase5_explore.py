"""
Phase 5: Retrieval Quality Upgrades Explorer
--------------------------------------------
Compares 4 retrieval strategies side-by-side on the same indexed workspace:
  A) Vector Only (dense cosine similarity)
  B) BM25 Only   (sparse exact keyword matching)
  C) Hybrid RRF  (Vector + BM25 fused via Reciprocal Rank Fusion, k=60)
  D) Hybrid + Cross-Encoder Reranker (optional: requires `sentence-transformers`)

Run:
  python phase5_explore.py
"""

from __future__ import annotations

from src import config
from src.ingestion import chunk_pages, load_directory
from src.retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    NumpyVectorStore,
    SearchResult,
    get_embedding_provider,
)

WORKSPACE_ID = "default"
CHUNK_SIZE = 75
CHUNK_OVERLAP = 15


def ensure_indexed(embedder, store: NumpyVectorStore) -> None:
    pages = load_directory(config.RAW_DIR)
    chunks = chunk_pages(
        pages,
        strategy="recursive",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    vectors = embedder.embed_texts([c.text for c in chunks])
    store.add_chunks(chunks, vectors, workspace_id=WORKSPACE_ID)


def print_results(label: str, results: list[SearchResult]) -> None:
    print(f"  {label}:")
    if not results:
        print("    (no matches)")
        return
    for rank, r in enumerate(results, start=1):
        snippet = " ".join(r.text.split())[:72]
        extra = f" (logit={r.metadata['raw_logit']})" if "raw_logit" in r.metadata else ""
        print(f"    #{rank} score={r.score:.4f}{extra} | {r.citation_label()} | {snippet}...")


def main() -> None:
    embedder = get_embedding_provider(use_cache=True)
    store = NumpyVectorStore()
    ensure_indexed(embedder, store)

    hybrid = HybridRetriever(vector_store=store, rrf_k=60)

    # Check if optional Cross-Encoder dependency is installed
    reranker: CrossEncoderReranker | None = None
    try:
        import sentence_transformers  # noqa: F401

        reranker = CrossEncoderReranker()
        print("Cross-Encoder reranker: ENABLED (sentence-transformers found)")
    except ImportError:
        print(
            "Cross-Encoder reranker: SKIPPED "
            "(install later with: pip install sentence-transformers)"
        )

    queries = [
        "EXP-402",                                                        # exact code (BM25 shines!)
        "Can I get my money back if I cancel my Pro subscription early?", # paraphrase (Vector shines!)
        "meal allowance during client travel",                            # mixed semantic + keyword
        "How many days can I work remotely?",                             # straightforward factual
    ]

    for query in queries:
        print("\n" + "=" * 76)
        print(f"QUERY: {query}")
        print("=" * 76)

        q_vec = embedder.embed_query(query)
        fused, parts = hybrid.search(
            query=query,
            query_embedding=q_vec,
            workspace_id=WORKSPACE_ID,
            top_k=3,
            candidate_k=10,
            vector_threshold=0.0,
        )
        print_results("A) Vector Only (Dense Cosine)", parts["vector"][:3])
        print_results("B) BM25 Only   (Sparse Keyword)", parts["bm25"][:3])
        print_results("C) Hybrid RRF  (Vector + BM25, k=60)", fused)

        if reranker is not None:
            reranked = reranker.rerank(query, fused, top_k=3)
            print_results("D) Hybrid + Cross-Encoder Rerank", reranked)


if __name__ == "__main__":
    main()
