"""
Embedding Providers + Content-Hash Disk Cache
---------------------------------------------
Pluggable embedding provider design:
  - `EmbeddingProvider` defines a clean interface (`embed_texts`, `embed_query`).
  - `GeminiEmbeddingProvider` / `OpenAIEmbeddingProvider` implement vendor calls.
  - `CachedEmbeddingProvider` wraps any provider with a SQLite cache keyed by
    `(model_name, sha256(text))` so identical chunks are never re-embedded.
"""

from __future__ import annotations

import hashlib
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from src import config


def _text_hash(text: str) -> str:
    """Stable SHA-256 fingerprint of normalized text."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


class EmbeddingProvider(ABC):
    """Abstract base class for any dense embedding model."""

    model_name: str

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), embedding_dim)."""

    def embed_query(self, query: str) -> np.ndarray:
        """Return a float32 vector of shape (embedding_dim,) for a single query."""
        return self.embed_texts([query])[0]


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        from google import genai

        key = api_key or config.GEMINI_API_KEY
        if not key or key.startswith("your_"):
            raise RuntimeError("Set GEMINI_API_KEY in doc-chat/.env before embedding.")
        self.client = genai.Client(api_key=key)
        self.model_name = model or config.GEMINI_EMBED_MODEL

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self.client.models.embed_content(model=self.model_name, contents=batch)
            vectors.extend(emb.values for emb in resp.embeddings)
        return np.array(vectors, dtype=np.float32)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        from openai import OpenAI

        key = api_key or config.OPENAI_API_KEY
        if not key or key.startswith("your_"):
            raise RuntimeError("Set OPENAI_API_KEY in doc-chat/.env before embedding.")
        self.client = OpenAI(api_key=key)
        self.model_name = model or config.OPENAI_EMBED_MODEL

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[list[float]] = []
        batch_size = 128
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self.client.embeddings.create(model=self.model_name, input=batch)
            vectors.extend(item.embedding for item in resp.data)
        return np.array(vectors, dtype=np.float32)


class CachedEmbeddingProvider(EmbeddingProvider):
    """
    SQLite-backed disk cache wrapping any `EmbeddingProvider`.

    Why this matters:
      - Re-running ingestion or copying a document to a second workspace hits
        the cache instead of paying for API calls again.
      - Tracks `hits` and `misses` so you can observe caching directly.
    """

    def __init__(
        self,
        inner: EmbeddingProvider,
        cache_path: Path | None = None,
    ) -> None:
        self.inner = inner
        self.model_name = inner.model_name
        self.cache_path = cache_path or (config.CACHE_DIR / "embedding_cache.db")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    model TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (model, text_hash)
                )
                """
            )

    def _load_many(self, hashes: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        if not hashes:
            return found
        with sqlite3.connect(self.cache_path) as conn:
            placeholders = ",".join("?" for _ in hashes)
            rows = conn.execute(
                f"SELECT text_hash, dim, vector FROM embeddings "
                f"WHERE model = ? AND text_hash IN ({placeholders})",
                [self.model_name, *hashes],
            ).fetchall()
        for h, dim, blob in rows:
            found[h] = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        return found

    def _save_many(self, items: list[tuple[str, np.ndarray]]) -> None:
        if not items:
            return
        with sqlite3.connect(self.cache_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings (model, text_hash, dim, vector) "
                "VALUES (?, ?, ?, ?)",
                [
                    (self.model_name, h, int(vec.shape[0]), vec.astype(np.float32).tobytes())
                    for h, vec in items
                ],
            )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        hashes = [_text_hash(t) for t in texts]
        cached = self._load_many(list(set(hashes)))

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        missing_hashes: list[str] = []
        seen_missing: set[str] = set()

        for idx, (text, h) in enumerate(zip(texts, hashes)):
            if h in cached:
                self.hits += 1
            elif h not in seen_missing:
                self.misses += 1
                seen_missing.add(h)
                missing_indices.append(idx)
                missing_texts.append(text)
                missing_hashes.append(h)

        if missing_texts:
            new_vecs = self.inner.embed_texts(missing_texts)
            to_save = []
            for h, vec in zip(missing_hashes, new_vecs):
                cached[h] = vec
                to_save.append((h, vec))
            self._save_many(to_save)

        return np.vstack([cached[h] for h in hashes]).astype(np.float32)


def get_embedding_provider(
    provider: str | None = None,
    use_cache: bool = True,
) -> EmbeddingProvider:
    """Factory returning the configured EmbeddingProvider (optionally cached)."""
    name = (provider or config.LLM_PROVIDER).strip().lower()
    if name == "openai":
        inner: EmbeddingProvider = OpenAIEmbeddingProvider()
    elif name == "gemini":
        inner = GeminiEmbeddingProvider()
    else:
        raise ValueError(f"Unsupported embedding provider: '{name}'. Use 'gemini' or 'openai'.")

    return CachedEmbeddingProvider(inner) if use_cache else inner
