"""
LLM-as-a-Judge Evaluator (RAG Triad + Refusal Accuracy)
-------------------------------------------------------
Uses an LLM at temperature=0.0 with a strict JSON rubric to grade:
  1. Faithfulness (1-5): Are ALL factual claims grounded in the retrieved context?
  2. Answer Relevance (1-5): Does the answer directly address the user's question?
  3. Refusal Correctness (bool): Did it cleanly refuse out-of-scope questions?
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.generation.llm import LLMProvider

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial evaluator grading a RAG (Retrieval-Augmented Generation) assistant.

Grade the assistant's answer against the provided context and user question.
Return ONLY a valid JSON object (no markdown fences, no extra prose) with these exact keys:
{
  "faithfulness": <integer 1 to 5>,
  "answer_relevance": <integer 1 to 5>,
  "refused": <boolean true if the assistant refused / said it lacked information, else false>,
  "reason": "<one concise sentence explaining your score>"
}

Rubric:
- faithfulness (1-5): 5 = every factual claim is directly supported by context (or it cleanly refused when context is missing). 1 = clearly fabricated/hallucinated facts not in context.
- answer_relevance (1-5): 5 = directly and completely answers the question (or properly refuses an out-of-scope question). 1 = off-topic or unhelpful.
- refused: true if the assistant explicitly declined to answer due to missing document information.
"""


@dataclass(slots=True)
class JudgeResult:
    faithfulness: int
    answer_relevance: int
    refused: bool
    refusal_correct: bool
    reason: str
    raw_output: str = ""


def parse_judge_json(raw_text: str) -> dict:
    """Safely parse JSON from an LLM judge response (handles ```json fences)."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def judge_answer(
    question: str,
    context_text: str,
    answer: str,
    should_refuse: bool,
    llm: LLMProvider,
) -> JudgeResult:
    """Grade one QA response using the configured LLMProvider at temperature=0.0."""
    user_prompt = (
        f"Should refuse (out-of-scope): {should_refuse}\n\n"
        f"Retrieved context:\n{context_text}\n\n"
        f"User question:\n{question}\n\n"
        f"Assistant answer:\n{answer}\n\n"
        "JSON evaluation:"
    )

    resp = llm.generate(
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.0,
    )

    try:
        data = parse_judge_json(resp.text)
        faithfulness = int(max(1, min(5, int(data.get("faithfulness", 1)))))
        relevance = int(max(1, min(5, int(data.get("answer_relevance", 1)))))
        refused = bool(data.get("refused", False))
        reason = str(data.get("reason", "")).strip()
    except Exception as exc:
        return JudgeResult(
            faithfulness=0,
            answer_relevance=0,
            refused=False,
            refusal_correct=False,
            reason=f"Failed to parse judge JSON: {exc}",
            raw_output=resp.text,
        )

    return JudgeResult(
        faithfulness=faithfulness,
        answer_relevance=relevance,
        refused=refused,
        refusal_correct=(refused == should_refuse),
        reason=reason,
        raw_output=resp.text,
    )
