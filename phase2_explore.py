"""
Phase 2: Embeddings, Caching & Vector Retrieval Explorer
--------------------------------------------------------
Connects Phase 1 (loader + recursive chunker) directly to Phase 2:
  1. Loads & chunks documents from `data/raw/`
  2. Embeds chunks using `CachedEmbeddingProvider` (SQLite disk cache)
  3. Indexes chunks into `NumpyVectorStore` scoped by `workspace_id="default"`
  4. Runs 4 test queries (paraphrase, factual, exact code, unrelated)
  5. Demonstrates `similarity_threshold` filtering & workspace isolation

Run TWICE in a row to watch the second run hit 100% cache with 0 API calls!

Run: python phase2_explore.py
"""

from __future__ import annotations

from src import config
from src.ingestion import chunk_pages, load_directory
from src.retrieval import NumpyVectorStore, get_embedding_provider

WORKSPACE_ID = "default"
# Smaller chunk size on our short sample_policy.md so each section is its own vector!
CHUNK_SIZE = 75
CHUNK_OVERLAP = 15
SIMILARITY_THRESHOLD = 0.55


def main() -> None:
    # 1. Load & chunk documents (Phase 1)
    pages = load_directory(config.RAW_DIR)
    chunks = chunk_pages(
        pages,
        strategy="recursive",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    print(f"Loaded {len(pages)} page(s) -> {len(chunks)} recursive chunk(s)")

    # 2. Embed chunks with disk cache (Phase 2)
    embedder = get_embedding_provider(use_cache=True)
    chunk_texts = [c.text for c in chunks]
    chunk_vectors = embedder.embed_texts(chunk_texts)

    print(
        f"Embedding provider : {embedder.model_name} | shape={chunk_vectors.shape} "
        f"| cache hits={embedder.hits}, misses={embedder.misses}"
    )

    # 3. Index into NumPy vector store
    store = NumpyVectorStore()
    added = store.add_chunks(chunks, chunk_vectors, workspace_id=WORKSPACE_ID)
    print(
        f"Vector store       : added {added} new chunk(s) to workspace='{WORKSPACE_ID}' "
        f"| docs={store.list_documents(WORKSPACE_ID)}"
    )

    # 4. Query the vector store
    queries = [
        "Can I get my money back if I cancel my Pro subscription early?",  # paraphrase
        "How many days a week can I work from home?",                      # factual
        "What project code goes on travel receipts?",                      # exact code
        "What is the best recipe for banana bread?",                       # unrelated!
    ]

    print("\n" + "=" * 70)
    print(f"SEMANTIC SEARCH RESULTS (threshold={SIMILARITY_THRESHOLD})")
    print("=" * 70)

    for query in queries:
        q_vec = embedder.embed_query(query)
        raw_hits = store.search(
            q_vec,
            workspace_id=WORKSPACE_ID,
            top_k=3,
            similarity_threshold=0.0,  # show all scores first so you can inspect!
        )
        filtered_hits = [h for h in raw_hits if h.score >= SIMILARITY_THRESHOLD]

        print(f"\nQ: {query}")
        print(f"   Passed threshold ({SIMILARITY_THRESHOLD}): {len(filtered_hits)} / {len(raw_hits)}")
        for rank, hit in enumerate(raw_hits, start=1):
            status = "KEEP" if hit.score >= SIMILARITY_THRESHOLD else "DROP"
            snippet = " ".join(hit.text.split())[:95]
            print(f"   #{rank} [{status}] score={hit.score:.4f} ({hit.citation_label()}) | {snippet}...")

    # 5. Workspace isolation check
    print("\n" + "=" * 70)
    print("WORKSPACE ISOLATION CHECK")
    print("=" * 70)
    sample_q = embedder.embed_query(queries[0])
    other_ws_hits = store.search(sample_q, workspace_id="legal_docs", top_k=3)
    print(f"Results in workspace='legal_docs' : {len(other_ws_hits)} (isolated from '{WORKSPACE_ID}'!)")

    print(
        f"\nFinal cache stats this run: hits={embedder.hits}, misses={embedder.misses} "
        f"(cache file: {embedder.cache_path})"
    )


if __name__ == "__main__":
    main()
