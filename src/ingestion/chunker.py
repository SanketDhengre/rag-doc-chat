"""
Text Chunker (Token-Aware)
--------------------------
Implements two classic RAG chunking strategies from scratch so you can compare them:

  1. fixed_token_chunking:
       Slices text strictly every `chunk_size` tokens with `chunk_overlap`.
       Simple & fast, but happily cuts sentences or headings right in half.

  2. recursive_chunking:
       Splits on natural boundaries in priority order:
         paragraph ("\\n\\n") -> line ("\\n") -> sentence (". ") -> word (" ") -> chars
       Packs pieces up to `chunk_size` tokens and carries a trailing token overlap
       into the next chunk so context across boundaries isn't lost.
"""

from __future__ import annotations

import hashlib
from typing import Literal

import tiktoken

from .models import DocumentChunk, DocumentPage

_ENCODER = tiktoken.get_encoding("cl100k_base")
ChunkStrategy = Literal["fixed", "recursive"]


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken's cl100k_base encoding."""
    if not text:
        return 0
    return len(_ENCODER.encode(text))


def compute_content_hash(text: str) -> str:
    """SHA-256 hash of chunk text (used for deduplication and embedding caching)."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _validate_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def fixed_token_chunking(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """Slice text strictly by token count with sliding-window overlap."""
    _validate_params(chunk_size, chunk_overlap)
    token_ids = _ENCODER.encode(text)
    if not token_ids:
        return []

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + chunk_size]
        chunk_text = _ENCODER.decode(window).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if start + chunk_size >= len(token_ids):
            break
    return chunks


def _split_recursive(text: str, max_tokens: int, separators: list[str]) -> list[str]:
    """Recursively break text until every piece fits within `max_tokens`."""
    if count_tokens(text) <= max_tokens:
        return [text]

    if not separators:
        # Fallback: hard token slice for giant unbroken strings (e.g., base64/URLs)
        return fixed_token_chunking(text, chunk_size=max_tokens, chunk_overlap=0)

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return fixed_token_chunking(text, chunk_size=max_tokens, chunk_overlap=0)

    parts = [p for p in text.split(sep) if p.strip()]
    if len(parts) <= 1:
        return _split_recursive(text, max_tokens, remaining_seps)

    result: list[str] = []
    for i, part in enumerate(parts):
        # Preserve the separator on all but the last piece so sentence periods/newlines stay intact
        piece = f"{part}{sep}" if i < len(parts) - 1 else part
        if count_tokens(piece) <= max_tokens:
            result.append(piece)
        else:
            result.extend(_split_recursive(piece, max_tokens, remaining_seps))
    return result


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    """Return roughly the last `overlap_tokens` tokens of text, trimmed to a clean start."""
    if overlap_tokens <= 0 or not text:
        return ""
    ids = _ENCODER.encode(text)
    if len(ids) <= overlap_tokens:
        return text.strip()
    snippet = _ENCODER.decode(ids[-overlap_tokens:])
    return snippet.lstrip()


def recursive_chunking(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Split text along natural boundaries (paragraphs -> lines -> sentences -> words),
    then greedily pack pieces up to `chunk_size` tokens with `chunk_overlap`.
    """
    _validate_params(chunk_size, chunk_overlap)
    cleaned = text.strip()
    if not cleaned:
        return []

    seps = separators if separators is not None else ["\n\n", "\n", ". ", " ", ""]
    atomic_pieces = _split_recursive(cleaned, chunk_size, seps)

    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for piece in atomic_pieces:
        piece_tokens = count_tokens(piece)

        if current_parts and current_tokens + piece_tokens > chunk_size:
            merged = "".join(current_parts).strip()
            if merged:
                chunks.append(merged)

            # Seed the next chunk with the trailing overlap from the chunk we just closed
            overlap_text = _tail_overlap(merged, chunk_overlap)
            if overlap_text and count_tokens(overlap_text) + piece_tokens <= chunk_size:
                current_parts = [overlap_text + " ", piece]
                current_tokens = count_tokens("".join(current_parts))
            else:
                current_parts = [piece]
                current_tokens = piece_tokens
        else:
            current_parts.append(piece)
            current_tokens += piece_tokens

    if current_parts:
        merged = "".join(current_parts).strip()
        if merged:
            chunks.append(merged)

    return chunks


def chunk_pages(
    pages: list[DocumentPage],
    strategy: ChunkStrategy = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    deduplicate: bool = True,
) -> list[DocumentChunk]:
    """Chunk a list of `DocumentPage` objects into provenance-tracked `DocumentChunk` items."""
    splitter = recursive_chunking if strategy == "recursive" else fixed_token_chunking

    chunks: list[DocumentChunk] = []
    seen_hashes: set[str] = set()
    doc_chunk_counters: dict[str, int] = {}

    for page in pages:
        raw_chunks = splitter(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for text in raw_chunks:
            content_hash = compute_content_hash(text)
            if deduplicate and content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)

            idx = doc_chunk_counters.get(page.doc_id, 0)
            doc_chunk_counters[page.doc_id] = idx + 1

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{page.doc_id}_{strategy}_{idx:04d}",
                    doc_id=page.doc_id,
                    filename=page.filename,
                    page_number=page.page_number,
                    chunk_index=idx,
                    text=text,
                    token_count=count_tokens(text),
                    content_hash=content_hash,
                    strategy=strategy,
                    source_path=page.source_path,
                    metadata={**page.extra, "file_type": page.file_type},
                )
            )

    return chunks
