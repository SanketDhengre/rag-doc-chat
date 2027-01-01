"""
Phase 6: Automated RAG Evaluation & Ablation Runner
---------------------------------------------------
Runs a repeatable evaluation suite against `data/eval/golden_qa.json`:
  1. Retrieval Ablation Table (FAST — no LLM calls needed!):
       Compares Vector Only vs. BM25 Only vs. Hybrid RRF using Hit@1, Hit@3, MRR.
  2. Optional End-to-End Generation + LLM-as-a-Judge (`--judge`):
       Generates real answers in QUERY mode using Hybrid RRF and grades:
         - Faithfulness (1-5)
         - Answer Relevance (1-5)
         - Refusal Accuracy (%)

Usage:
  python phase6_evaluate.py          # fast retrieval ablation table
  python phase6_evaluate.py --judge  # retrieval + LLM-as-a-Judge generation eval
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src import config
from src.eval import aggregate_retrieval_metrics, evaluate_retrieval_item, judge_answer
from src.generation import DEFAULT_REFUSAL_MESSAGE, build_prompts, get_llm_provider
from src.ingestion import chunk_pages, load_directory
from src.retrieval import HybridRetriever, NumpyVectorStore, get_embedding_provider

GOLDEN_PATH = config.DATA_DIR / "eval" / "golden_qa.json"
REPORT_PATH = config.DATA_DIR / "eval" / "last_report.json"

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
    store.add_chunks(chunks, vectors, workspace_id=WORKSPACE_ID)


def run_retrieval_ablation(
    golden: list[dict],
    embedder,
    hybrid: HybridRetriever,
) -> dict:
    answerable = [item for item in golden if not item.get("should_refuse", False)]
    modes = {
        "vector_only": [],
        "bm25_only": [],
        "hybrid_rrf": [],
    }

    for item in answerable:
        q_vec = embedder.embed_query(item["question"])
        fused, parts = hybrid.search(
            query=item["question"],
            query_embedding=q_vec,
            workspace_id=WORKSPACE_ID,
            top_k=TOP_K,
            candidate_k=15,
            vector_threshold=0.0,
        )
        modes["vector_only"].append(evaluate_retrieval_item(parts["vector"], item, k=TOP_K))
        modes["bm25_only"].append(evaluate_retrieval_item(parts["bm25"], item, k=TOP_K))
        modes["hybrid_rrf"].append(evaluate_retrieval_item(fused, item, k=TOP_K))

    summary = {name: aggregate_retrieval_metrics(items, k=TOP_K) for name, items in modes.items()}

    print("\n" + "=" * 72)
    print(f"RETRIEVAL ABLATION TABLE ({len(answerable)} answerable questions | k={TOP_K})")
    print("=" * 72)
    print(f"{'Strategy':<18} {'Hit@1':>10} {f'Hit@{TOP_K}':>10} {'MRR':>10}")
    print("-" * 52)
    for name, m in summary.items():
        print(f"{name:<18} {m['hit_at_1']:>10.2%} {m[f'hit_at_{TOP_K}']:>10.2%} {m['mrr']:>10.4f}")

    # Show any per-question misses on Hybrid RRF so you can debug immediately
    misses = [x for x in modes["hybrid_rrf"] if x["first_relevant_rank"] is None]
    if misses:
        print("\nHybrid RRF misses:")
        for miss in misses:
            print(f"  - [{miss['id']}] {miss['question']}")
    else:
        print(f"\nHybrid RRF found the relevant chunk inside top-{TOP_K} for every answerable question!")

    return {"summary": summary, "details": modes}


def run_judge_eval(
    golden: list[dict],
    embedder,
    hybrid: HybridRetriever,
    llm,
) -> dict:
    print("\n" + "=" * 72)
    print(f"LLM-AS-A-JUDGE GENERATION EVAL ({len(golden)} questions | QUERY mode)")
    print("=" * 72)

    records: list[dict] = []
    for item in golden:
        question = item["question"]
        should_refuse = bool(item.get("should_refuse", False))

        q_vec = embedder.embed_query(question)
        # Check dense threshold first so out-of-scope queries short-circuit honestly
        dense_hits = hybrid.vector_store.search(
            q_vec,
            workspace_id=WORKSPACE_ID,
            top_k=TOP_K,
            similarity_threshold=SIMILARITY_THRESHOLD,
        )

        if not dense_hits:
            answer = DEFAULT_REFUSAL_MESSAGE
            context_text = "(no chunks passed similarity threshold)"
            short_circuited = True
        else:
            fused, _ = hybrid.search(
                query=question,
                query_embedding=q_vec,
                workspace_id=WORKSPACE_ID,
                top_k=TOP_K,
                candidate_k=15,
                vector_threshold=SIMILARITY_THRESHOLD,
            )
            system_prompt, user_prompt, manifest = build_prompts(
                question=question,
                retrieved=fused,
                mode="query",
                refusal_message=DEFAULT_REFUSAL_MESSAGE,
            )
            resp = llm.generate(system_prompt, user_prompt, temperature=0.0)
            answer = resp.text
            context_text = "\n\n".join(f"[Source {s['source_num']}] {s['text']}" for s in manifest)
            short_circuited = False

        grade = judge_answer(
            question=question,
            context_text=context_text,
            answer=answer,
            should_refuse=should_refuse,
            llm=llm,
        )

        status = "PASS" if grade.refusal_correct and grade.faithfulness >= 4 else "CHECK"
        print(
            f"  [{status}] {item['id']} ({item['category']:<12}) | "
            f"faith={grade.faithfulness}/5 | rel={grade.answer_relevance}/5 | "
            f"refused={grade.refused} (expected={should_refuse})"
        )
        print(f"         reason: {grade.reason}")

        records.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "should_refuse": should_refuse,
                "short_circuited": short_circuited,
                "answer": answer,
                "faithfulness": grade.faithfulness,
                "answer_relevance": grade.answer_relevance,
                "refused": grade.refused,
                "refusal_correct": grade.refusal_correct,
                "reason": grade.reason,
            }
        )
        time.sleep(0.5)  # gentle pacing for API rate limits

    n = max(len(records), 1)
    summary = {
        "count": len(records),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in records) / n, 2),
        "avg_answer_relevance": round(sum(r["answer_relevance"] for r in records) / n, 2),
        "refusal_accuracy": round(sum(1 for r in records if r["refusal_correct"]) / n, 4),
    }

    print("\n" + "-" * 52)
    print(f"Avg Faithfulness     : {summary['avg_faithfulness']:.2f} / 5.00")
    print(f"Avg Answer Relevance : {summary['avg_answer_relevance']:.2f} / 5.00")
    print(f"Refusal Accuracy     : {summary['refusal_accuracy']:.2%}")
    print("-" * 52)

    return {"summary": summary, "details": records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 RAG evaluation runner")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Also generate answers and score them with LLM-as-a-Judge.",
    )
    args = parser.parse_args()

    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"Golden QA file not found: {GOLDEN_PATH}")

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    embedder = get_embedding_provider(use_cache=True)
    store = NumpyVectorStore()
    ensure_indexed(embedder, store)
    hybrid = HybridRetriever(vector_store=store, rrf_k=60)

    report = {
        "retrieval": run_retrieval_ablation(golden, embedder, hybrid),
    }

    if args.judge:
        llm = get_llm_provider()
        report["generation_judge"] = run_judge_eval(golden, embedder, hybrid, llm)
    else:
        print("\nTip: run `python phase6_evaluate.py --judge` to also score faithfulness & relevance!")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
