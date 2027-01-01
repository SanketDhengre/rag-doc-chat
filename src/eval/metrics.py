"""
Deterministic Retrieval Metrics (No LLM Needed)
-----------------------------------------------
Measures how well a retriever finds the RIGHT chunk before the LLM ever runs:
  - Hit@K (Recall@K for single-target QA):
      1.0 if at least one relevant chunk appears in the top K results, else 0.0.
  - MRR (Mean Reciprocal Rank):
      1 / rank of the FIRST relevant chunk (1.0 for rank #1, 0.5 for rank #2,
      0.33 for rank #3, 0.0 if not found in top K).
"""

from __future__ import annotations

from src.retrieval.vector_store import SearchResult


def is_relevant_result(result: SearchResult, item: dict) -> bool:
    """Check if a retrieved chunk matches the golden expected source and keywords."""
    expected_file = item.get("expected_filename")
    if expected_file and result.filename != expected_file:
        return False

    expected_page = item.get("expected_page")
    if expected_page is not None and result.page_number != expected_page:
        return False

    keywords = item.get("expected_keywords") or []
    if keywords:
        lowered = result.text.lower()
        return all(kw.lower() in lowered for kw in keywords)

    return bool(expected_file)


def evaluate_retrieval_item(
    results: list[SearchResult],
    item: dict,
    k: int = 3,
) -> dict:
    """Compute Hit@1, Hit@K, and Reciprocal Rank for one answerable question."""
    top_results = results[:k]
    first_rank: int | None = None

    for rank, res in enumerate(top_results, start=1):
        if is_relevant_result(res, item):
            first_rank = rank
            break

    return {
        "id": item["id"],
        "category": item.get("category", "unknown"),
        "question": item["question"],
        "first_relevant_rank": first_rank,
        "hit_at_1": 1.0 if first_rank == 1 else 0.0,
        f"hit_at_{k}": 1.0 if first_rank is not None else 0.0,
        "reciprocal_rank": (1.0 / first_rank) if first_rank is not None else 0.0,
    }


def aggregate_retrieval_metrics(per_item: list[dict], k: int = 3) -> dict:
    """Average Hit@1, Hit@K, and MRR across all answerable test questions."""
    if not per_item:
        return {"count": 0, "hit_at_1": 0.0, f"hit_at_{k}": 0.0, "mrr": 0.0}

    n = len(per_item)
    return {
        "count": n,
        "hit_at_1": round(sum(x["hit_at_1"] for x in per_item) / n, 4),
        f"hit_at_{k}": round(sum(x[f"hit_at_{k}"] for x in per_item) / n, 4),
        "mrr": round(sum(x["reciprocal_rank"] for x in per_item) / n, 4),
    }
