"""Evaluation package: deterministic retrieval metrics and LLM-as-a-Judge grading."""

from .judge import JudgeResult, judge_answer
from .metrics import (
    aggregate_retrieval_metrics,
    evaluate_retrieval_item,
    is_relevant_result,
)

__all__ = [
    "is_relevant_result",
    "evaluate_retrieval_item",
    "aggregate_retrieval_metrics",
    "JudgeResult",
    "judge_answer",
]
