"""
Phase 3: End-to-End CLI Chat with Documents (RAG MVP)
-----------------------------------------------------
Connects Phase 1 (ingestion) + Phase 2 (cached embeddings + vector store) +
Phase 3 (grounded prompts, citations, Query vs. Chat mode, short-circuit refusal).

Commands inside the chat:
  /mode query   -> Strict RAG: answer ONLY from docs, refuse otherwise
  /mode chat    -> Hybrid: prefer docs (cited), supplement with general knowledge
  /sources      -> Toggle showing retrieved source snippets & scores
  /quit         -> Exit

Run:
  python phase3_chat.py
"""

from __future__ import annotations

import time

from src import config
from src.generation import (
    DEFAULT_REFUSAL_MESSAGE,
    ChatMode,
    build_prompts,
    get_llm_provider,
)
from src.ingestion import chunk_pages, load_directory
from src.retrieval import NumpyVectorStore, get_embedding_provider

WORKSPACE_ID = "default"
CHUNK_SIZE = 75
CHUNK_OVERLAP = 15
TOP_K = 3
SIMILARITY_THRESHOLD = 0.55


def ensure_indexed(embedder, store: NumpyVectorStore) -> None:
    pages = load_directory(config.RAW_DIR)
    chunks = chunk_pages(
        pages,
        strategy="recursive",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    vectors = embedder.embed_texts([c.text for c in chunks])
    added = store.add_chunks(chunks, vectors, workspace_id=WORKSPACE_ID)
    docs = store.list_documents(WORKSPACE_ID)
    print(
        f"Indexed workspace='{WORKSPACE_ID}' | docs={len(docs)} | "
        f"added={added} new chunk(s) | cache hits={embedder.hits}, misses={embedder.misses}"
    )


def answer_question(
    question: str,
    mode: ChatMode,
    embedder,
    store: NumpyVectorStore,
    llm,
    show_sources: bool = True,
) -> None:
    t0 = time.perf_counter()

    # 1. Embed query & retrieve chunks above threshold
    q_vec = embedder.embed_query(question)
    hits = store.search(
        q_vec,
        workspace_id=WORKSPACE_ID,
        top_k=TOP_K,
        similarity_threshold=SIMILARITY_THRESHOLD,
    )

    # 2. Short-circuit in QUERY mode if nothing relevant was retrieved!
    #    Saves an LLM call, lowers latency, and guarantees zero hallucination.
    if mode == "query" and not hits:
        print(f"\nAssistant ({mode}): {DEFAULT_REFUSAL_MESSAGE}")
        print(
            f"  [short-circuit: 0 chunks >= {SIMILARITY_THRESHOLD}, LLM skipped "
            f"| {int((time.perf_counter() - t0) * 1000)} ms]"
        )
        return

    # 3. Build grounded prompts with explicit [Source N] tags
    system_prompt, user_prompt, manifest = build_prompts(
        question=question,
        retrieved=hits,
        mode=mode,
        refusal_message=DEFAULT_REFUSAL_MESSAGE,
    )

    # 4. Generate answer (streaming tokens for fast perceived latency)
    temperature = 0.0 if mode == "query" else 0.4
    print(f"\nAssistant ({mode}): ", end="", flush=True)
    for token in llm.stream(system_prompt, user_prompt, temperature=temperature):
        print(token, end="", flush=True)
    print()

    latency_ms = int((time.perf_counter() - t0) * 1000)

    # 5. Print sources & stats
    if show_sources and manifest:
        print("  Sources:")
        for src in manifest:
            snippet = " ".join(src["text"].split())[:90]
            print(
                f"    [Source {src['source_num']}] {src['label']} "
                f"(score={src['score']}) | {snippet}..."
            )
    elif show_sources:
        print("  Sources: (none passed threshold — answered with general knowledge)")

    print(
        f"  [mode={mode} | temp={temperature} | chunks={len(manifest)} "
        f"| total={latency_ms} ms | model={llm.model_name}]"
    )


def main() -> None:
    embedder = get_embedding_provider(use_cache=True)
    store = NumpyVectorStore()
    llm = get_llm_provider()

    ensure_indexed(embedder, store)

    mode: ChatMode = "query"
    show_sources = True

    print("\n" + "=" * 70)
    print("DOC-CHAT MVP (Phase 3) — Type a question or a command:")
    print("  /mode query | /mode chat | /sources | /quit")
    print("=" * 70)

    while True:
        try:
            user_input = input(f"\nYou [{mode}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/quit", "exit", "quit"}:
            print("Goodbye!")
            break
        if user_input.lower() == "/mode query":
            mode = "query"
            print("Switched to QUERY mode (strict RAG — refuses if missing from docs).")
            continue
        if user_input.lower() == "/mode chat":
            mode = "chat"
            print("Switched to CHAT mode (docs + general knowledge).")
            continue
        if user_input.lower() == "/sources":
            show_sources = not show_sources
            print(f"Show sources: {show_sources}")
            continue

        answer_question(user_input, mode, embedder, store, llm, show_sources=show_sources)


if __name__ == "__main__":
    main()
