"""
Document Loader (Collector Layer)
---------------------------------
Parses .pdf, .md, .txt, and .docx files into clean `DocumentPage` objects while
preserving metadata (`doc_id`, `filename`, `page_number`) so later phases can
produce trustworthy citations.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import DocumentPage

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


def compute_file_hash(file_path: Path) -> str:
    """Stable short doc_id derived from the file's raw bytes."""
    sha = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha.update(block)
    return sha.hexdigest()[:16]


def clean_text(text: str) -> str:
    """
    Normalize common extraction artifacts without destroying paragraph structure:
      - Normalize Windows/old Mac line endings to '\\n'
      - Rejoin words split across PDF line breaks (e.g., 'reim-\\nburse' -> 'reimburse')
      - Collapse repeated horizontal spaces/tabs
      - Collapse 3+ consecutive newlines into 2 newlines (keep paragraph breaks)
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")  # non-breaking spaces from PDFs
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_pdf(file_path: Path, doc_id: str) -> list[DocumentPage]:
    import fitz  # PyMuPDF

    pages: list[DocumentPage] = []
    with fitz.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf, start=1):
            raw_text = page.get_text("text")
            cleaned = clean_text(raw_text)
            if not cleaned:
                continue  # skip blank or image-only pages (OCR is a Phase 7 stretch goal)
            pages.append(
                DocumentPage(
                    doc_id=doc_id,
                    filename=file_path.name,
                    page_number=page_idx,
                    text=cleaned,
                    source_path=str(file_path.resolve()),
                    file_type=".pdf",
                    extra={"total_pages": len(pdf)},
                )
            )
    return pages


def _load_plain_text(file_path: Path, doc_id: str) -> list[DocumentPage]:
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw_text)
    if not cleaned:
        return []
    return [
        DocumentPage(
            doc_id=doc_id,
            filename=file_path.name,
            page_number=1,
            text=cleaned,
            source_path=str(file_path.resolve()),
            file_type=file_path.suffix.lower(),
        )
    ]


def _load_docx(file_path: Path, doc_id: str) -> list[DocumentPage]:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "Reading .docx files requires python-docx. Install it with: pip install python-docx"
        ) from exc

    doc = Document(str(file_path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    cleaned = clean_text("\n\n".join(paragraphs))
    if not cleaned:
        return []
    return [
        DocumentPage(
            doc_id=doc_id,
            filename=file_path.name,
            page_number=1,
            text=cleaned,
            source_path=str(file_path.resolve()),
            file_type=".docx",
        )
    ]


def load_document(file_path: str | Path) -> list[DocumentPage]:
    """Load a single supported document into a list of cleaned `DocumentPage` items."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}' for {path.name}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    doc_id = compute_file_hash(path)

    if ext == ".pdf":
        return _load_pdf(path, doc_id)
    if ext in {".txt", ".md"}:
        return _load_plain_text(path, doc_id)
    return _load_docx(path, doc_id)


def load_directory(directory: str | Path) -> list[DocumentPage]:
    """Load all supported documents in a directory (sorted by filename)."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    all_pages: list[DocumentPage] = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            all_pages.extend(load_document(path))
    return all_pages
