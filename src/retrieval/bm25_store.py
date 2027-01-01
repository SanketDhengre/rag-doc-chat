"""
BM25 Sparse Keyword Retriever (Implemented From Scratch)
--------------------------------------------------------
Why BM25 matters in RAG:
  Dense vector embeddings capture MEANING ("money back" ~= "full refund"),
  but can blur exact identifiers, product SKUs, error codes, or acronyms
  (like "EXP-402"). Okapi BM25 scores exact term overlap using:
    1. IDF (Inverse Document Frequency): rare words count more than "the"/"is".
    2. TF saturation (k1): repeating a word 10x helps, but with diminishing returns.
    3. Length normalization (b): avoids unfairly favoring giant chunks.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from src.retrieval.vector_store import SearchResult

# Matches words, numbers, and hyphenated codes (e.g. EXP-402, v2.1)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Lowercase tokenizer that preserves hyphenated identifiers AND their parts.
    Example: 'EXP-402' -> ['exp-402', 'exp', '402'] so either form matches!
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if "-" in raw or "_" in raw:
            tokens.extend(part for part in re.split(r"[-_]", raw) if part)
    return tokens


class BM25Index:
    """Pure-Python Okapi BM25 index over workspace document records."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def search(
        self,
        query: str,
        records: list[dict],
        workspace_id: str = "default",
        top_k: int = 10,
        doc_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens or not records:
            return []

        allowed_docs = set(doc_ids) if doc_ids else None
        candidates = [
            rec
            for rec in records
            if rec.get("workspace_id") == workspace_id
            and (allowed_docs is None or rec.get("doc_id") in allowed_docs)
        ]
        if not candidates:
            return []

        # Tokenize candidate documents & gather corpus statistics
        doc_tokens = [tokenize_for_bm25(rec["text"]) for rec in candidates]
        doc_lengths = [len(toks) for toks in doc_tokens]
        n_docs = len(candidates)
        avgdl = sum(doc_lengths) / max(n_docs, 1)

        # Document frequency: how many chunks contain each term at least once
        df: Counter[str] = Counter()
        term_freqs: list[Counter[str]] = []
        for toks in doc_tokens:
            tf = Counter(toks)
            term_freqs.append(tf)
            for term in tf:
                df[term] += 1

        # Compute Okapi BM25 score for each candidate chunk
        scored: list[tuple[float, dict]] = []
        unique_q_terms = set(query_tokens)

        for rec, tf, dl in zip(candidates, term_freqs, doc_lengths):
            score = 0.0
            for term in unique_q_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                # Standard Robertson-Sparck Jones IDF with +1 smoothing (always >= 0)
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(avgdl, 1e-9)))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                scored.append((score, rec))

        scored.sort(key=lambda item: item[0], reverse=True)

        results: list[SearchResult] = []
        for score, rec in scored[:top_k]:
            results.append(
                SearchResult(
                    chunk_id=rec["chunk_id"],
                    doc_id=rec["doc_id"],
                    workspace_id=rec["workspace_id"],
                    filename=rec["filename"],
                    page_number=rec["page_number"],
                    text=rec["text"],
                    score=float(score),
                    metadata={**rec.get("metadata", {}), "retriever": "bm25"},
                )
            )
        return results
