"""
Phase 1: Document Ingestion, Parsing & Chunking Explorer
--------------------------------------------------------
Loads every supported file in `data/raw/` (.pdf, .md, .txt, .docx) and compares:
  1. Fixed-size token chunking   (simple sliding window)
  2. Recursive boundary chunking (respects paragraphs, lines, and sentences)

We deliberately use a SMALL chunk size (chunk_size=75, overlap=15) here so you can
visually inspect multiple chunks and see overlap & boundary behavior clearly on
`sample_policy.md`. In production (Phase 2+), we'll bump it to ~400-500 tokens.

Run: python phase1_explore.py
"""

from __future__ import annotations

from pathlib import Path

from src.ingestion import chunk_pages, count_tokens, load_directory

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
CHUNK_SIZE = 75
CHUNK_OVERLAP = 15


def print_chunks(title: str, chunks) -> None:
    print("\n" + "=" * 70)
    print(f"{title} ({len(chunks)} chunks | size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print("=" * 70)
    for chunk in chunks[:6]:  # cap preview if you drop in a huge PDF
        print(
            f"\n--- [{chunk.chunk_id}] {chunk.citation_label()} "
            f"| tokens={chunk.token_count} | hash={chunk.content_hash} ---"
        )
        print(chunk.text)
    if len(chunks) > 6:
        print(f"\n... ({len(chunks) - 6} more chunks omitted from preview)")


def main() -> None:
    pages = load_directory(RAW_DIR)
    if not pages:
        print(f"No supported documents found in {RAW_DIR.resolve()}")
        return

    print("=" * 70)
    print(f"LOADED {len(pages)} PAGE(S) FROM {RAW_DIR}")
    print("=" * 70)
    for p in pages:
        print(
            f"  - {p.filename} (p.{p.page_number}) | doc_id={p.doc_id} "
            f"| tokens={count_tokens(p.text)}"
        )

    fixed_chunks = chunk_pages(
        pages,
        strategy="fixed",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    recursive_chunks = chunk_pages(
        pages,
        strategy="recursive",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    print_chunks("STRATEGY 1: FIXED-SIZE TOKEN CHUNKING", fixed_chunks)
    print_chunks("STRATEGY 2: RECURSIVE BOUNDARY CHUNKING", recursive_chunks)

    print("\n" + "=" * 70)
    print("DEDUPLICATION CHECK (content_hash)")
    print("=" * 70)
    duplicated_pages = pages + [pages[0]]
    deduped = chunk_pages(
        duplicated_pages,
        strategy="recursive",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        deduplicate=True,
    )
    raw_dup = chunk_pages(
        duplicated_pages,
        strategy="recursive",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        deduplicate=False,
    )
    print(f"Without dedup : {len(raw_dup)} chunks")
    print(f"With dedup    : {len(deduped)} chunks (duplicate page skipped automatically!)")


if __name__ == "__main__":
    main()
