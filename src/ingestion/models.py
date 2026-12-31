"""Data structures for parsed pages and chunked text with provenance metadata."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class DocumentPage:
    """A single extracted page (or whole file for non-paged formats like .md/.txt)."""

    doc_id: str
    filename: str
    page_number: int  # 1-indexed
    text: str
    source_path: str
    file_type: str
    extra: dict = field(default_factory=dict)


@dataclass(slots=True)
class DocumentChunk:
    """A retrieval-ready chunk linked back to its exact source document and page."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int  # 0-indexed within the document
    text: str
    token_count: int
    content_hash: str  # SHA-256 of normalized chunk text (for caching & deduplication)
    strategy: str  # "fixed" or "recursive"
    source_path: str
    metadata: dict = field(default_factory=dict)

    def citation_label(self) -> str:
        """Human-readable label used in prompts and UI source cards."""
        return f"{self.filename} | p.{self.page_number}"
