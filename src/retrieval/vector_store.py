"""
Vector Stores (First-Principles NumPy + Embedded LanceDB)
--------------------------------------------------------
Follows a clean `VectorStore` interface so you can learn the exact math with NumPy first, then swap in a real embedded
vector database (LanceDB) with zero changes to the rest of your app.

Both stores support:
  - Workspace isolation (`workspace_id`)
  - Optional filename / doc_id filtering
  - Similarity threshold cutoff (`similarity_threshold`)
  - Clean deletion by `doc_id`
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import config
from src.ingestion.models import DocumentChunk


def l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """Scale each row vector to length 1.0 so dot product == cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


def l2_normalize_vector(vec: np.ndarray) -> np.ndarray:
    """Scale a single 1D vector to length 1.0."""
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm else vec.astype(np.float32)


@dataclass(slots=True)
class SearchResult:
    """A single retrieved chunk paired with its similarity score."""

    chunk_id: str
    doc_id: str
    workspace_id: str
    filename: str
    page_number: int
    text: str
    score: float
    metadata: dict = field(default_factory=dict)

    def citation_label(self) -> str:
        return f"{self.filename} | p.{self.page_number}"


class VectorStore(ABC):
    """Abstract interface for storing and querying document chunk embeddings."""

    @abstractmethod
    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        workspace_id: str = "default",
    ) -> int:
        """Insert chunks + vectors into the store scoped to `workspace_id`."""

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        workspace_id: str = "default",
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        doc_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        """Return up to `top_k` matches above `similarity_threshold`."""

    @abstractmethod
    def delete_document(self, doc_id: str, workspace_id: str = "default") -> int:
        """Delete all chunks for a document inside a workspace. Returns count removed."""

    @abstractmethod
    def list_documents(self, workspace_id: str = "default") -> list[dict]:
        """List unique documents currently indexed in a workspace."""


class NumpyVectorStore(VectorStore):
    """
    Step 2a: Exact Cosine Similarity Search in Plain NumPy.

    Great for learning & small/medium collections (thousands of chunks):
      - All vectors are stored L2-normalized in a 2D matrix of shape (N, D).
      - Searching computes cosine similarity against EVERY chunk in one fast
        matrix-vector multiply: `scores = self._matrix @ query_vec`.
      - Persists cleanly to disk as `.npz` (vectors) + `.json` (metadata).
    """

    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = store_dir or (config.DB_DIR / "numpy_store")
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.vectors_path = self.store_dir / "vectors.npz"
        self.meta_path = self.store_dir / "metadata.json"

        self._matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._records: list[dict] = []
        self._load()

    def _load(self) -> None:
        if self.vectors_path.exists() and self.meta_path.exists():
            data = np.load(self.vectors_path)
            self._matrix = data["vectors"].astype(np.float32)
            self._records = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        np.savez_compressed(self.vectors_path, vectors=self._matrix)
        self.meta_path.write_text(json.dumps(self._records, indent=2), encoding="utf-8")

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        workspace_id: str = "default",
    ) -> int:
        if not chunks:
            return 0
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks count and embeddings row count must match")

        normed = l2_normalize_matrix(embeddings)

        # Upsert behavior: skip duplicates sharing the same (workspace_id, chunk_id)
        existing_keys = {(r["workspace_id"], r["chunk_id"]) for r in self._records}
        keep_indices: list[int] = []
        new_records: list[dict] = []

        for idx, chunk in enumerate(chunks):
            key = (workspace_id, chunk.chunk_id)
            if key in existing_keys:
                continue
            existing_keys.add(key)
            keep_indices.append(idx)
            new_records.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "workspace_id": workspace_id,
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "token_count": chunk.token_count,
                    "content_hash": chunk.content_hash,
                    "metadata": chunk.metadata,
                }
            )

        if not keep_indices:
            return 0

        new_vecs = normed[keep_indices]
        if self._matrix.size == 0:
            self._matrix = new_vecs
        else:
            if self._matrix.shape[1] != new_vecs.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: store has {self._matrix.shape[1]}, "
                    f"got {new_vecs.shape[1]}. Clear {self.store_dir} if you changed models."
                )
            self._matrix = np.vstack([self._matrix, new_vecs])

        self._records.extend(new_records)
        self._save()
        return len(new_records)

    def search(
        self,
        query_embedding: np.ndarray,
        workspace_id: str = "default",
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        doc_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        if self._matrix.size == 0 or not self._records:
            return []

        allowed_docs = set(doc_ids) if doc_ids else None
        candidate_indices = [
            i
            for i, rec in enumerate(self._records)
            if rec["workspace_id"] == workspace_id
            and (allowed_docs is None or rec["doc_id"] in allowed_docs)
        ]
        if not candidate_indices:
            return []

        q_vec = l2_normalize_vector(query_embedding)
        candidate_matrix = self._matrix[candidate_indices]

        # Exact cosine similarity via vectorized dot product (all vectors have norm=1.0)
        scores = candidate_matrix @ q_vec

        # Sort descending by score
        order = np.argsort(-scores)
        results: list[SearchResult] = []
        for pos in order:
            score = float(scores[pos])
            if score < similarity_threshold:
                break  # sorted descending, so everything after is also below threshold
            rec = self._records[candidate_indices[int(pos)]]
            results.append(
                SearchResult(
                    chunk_id=rec["chunk_id"],
                    doc_id=rec["doc_id"],
                    workspace_id=rec["workspace_id"],
                    filename=rec["filename"],
                    page_number=rec["page_number"],
                    text=rec["text"],
                    score=score,
                    metadata=rec.get("metadata", {}),
                )
            )
            if len(results) >= top_k:
                break

        return results

    def delete_document(self, doc_id: str, workspace_id: str = "default") -> int:
        keep_indices = [
            i
            for i, rec in enumerate(self._records)
            if not (rec["workspace_id"] == workspace_id and rec["doc_id"] == doc_id)
        ]
        removed = len(self._records) - len(keep_indices)
        if removed == 0:
            return 0

        self._records = [self._records[i] for i in keep_indices]
        if keep_indices:
            self._matrix = self._matrix[keep_indices]
        else:
            self._matrix = np.empty((0, 0), dtype=np.float32)
        self._save()
        return removed

    def list_documents(self, workspace_id: str = "default") -> list[dict]:
        docs: dict[str, dict] = {}
        for rec in self._records:
            if rec["workspace_id"] != workspace_id:
                continue
            d_id = rec["doc_id"]
            if d_id not in docs:
                docs[d_id] = {
                    "doc_id": d_id,
                    "filename": rec["filename"],
                    "chunk_count": 0,
                }
            docs[d_id]["chunk_count"] += 1
        return list(docs.values())


class LanceDBVectorStore(VectorStore):
    """
    Step 2b: Embedded LanceDB Vector Store.

    Install when ready: pip install lancedb
    Uses disk-backed Arrow/Lance tables and supports approximate nearest neighbor
    (ANN) indexing when collections grow large.
    """

    def __init__(
        self,
        store_dir: Path | None = None,
        table_name: str = "document_chunks",
    ) -> None:
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError(
                "LanceDB is optional for Phase 2b. Install it with: pip install lancedb"
            ) from exc

        self.store_dir = store_dir or (config.DB_DIR / "lancedb")
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.table_name = table_name
        self._db = lancedb.connect(str(self.store_dir))

    def _get_table(self):
        if self.table_name in self._db.table_names():
            return self._db.open_table(self.table_name)
        return None

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        workspace_id: str = "default",
    ) -> int:
        if not chunks:
            return 0
        normed = l2_normalize_matrix(embeddings)
        rows = [
            {
                "vector": normed[i].tolist(),
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "workspace_id": workspace_id,
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "content_hash": chunk.content_hash,
                "metadata_json": json.dumps(chunk.metadata),
            }
            for i, chunk in enumerate(chunks)
        ]

        table = self._get_table()
        if table is None:
            self._db.create_table(self.table_name, data=rows)
            return len(rows)

        # Upsert per document to avoid duplicate chunks on re-ingest
        for doc_id in {c.doc_id for c in chunks}:
            table.delete(f"workspace_id = '{workspace_id}' AND doc_id = '{doc_id}'")
        table.add(rows)
        return len(rows)

    def search(
        self,
        query_embedding: np.ndarray,
        workspace_id: str = "default",
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        doc_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        table = self._get_table()
        if table is None:
            return []

        q_vec = l2_normalize_vector(query_embedding).tolist()
        where_clause = f"workspace_id = '{workspace_id}'"
        if doc_ids:
            quoted = ", ".join(f"'{d}'" for d in doc_ids)
            where_clause += f" AND doc_id IN ({quoted})"

        rows = (
            table.search(q_vec)
            .metric("cosine")
            .where(where_clause)
            .limit(top_k)
            .to_list()
        )

        results: list[SearchResult] = []
        for row in rows:
            # LanceDB cosine distance is (1 - cosine_similarity)
            score = 1.0 - float(row.get("_distance", 1.0))
            if score < similarity_threshold:
                continue
            results.append(
                SearchResult(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    workspace_id=row["workspace_id"],
                    filename=row["filename"],
                    page_number=row["page_number"],
                    text=row["text"],
                    score=score,
                    metadata=json.loads(row.get("metadata_json") or "{}"),
                )
            )
        return results

    def delete_document(self, doc_id: str, workspace_id: str = "default") -> int:
        table = self._get_table()
        if table is None:
            return 0
        before = table.count_rows()
        table.delete(f"workspace_id = '{workspace_id}' AND doc_id = '{doc_id}'")
        return max(0, before - table.count_rows())

    def list_documents(self, workspace_id: str = "default") -> list[dict]:
        table = self._get_table()
        if table is None:
            return []
        df = table.search().where(f"workspace_id = '{workspace_id}'").select(["doc_id", "filename"]).to_list()
        counts: dict[str, dict] = {}
        for row in df:
            d_id = row["doc_id"]
            if d_id not in counts:
                counts[d_id] = {"doc_id": d_id, "filename": row["filename"], "chunk_count": 0}
            counts[d_id]["chunk_count"] += 1
        return list(counts.values())
