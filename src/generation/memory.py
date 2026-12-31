"""
Conversation Memory & Query Rewriting
-------------------------------------
Problem in Phase 3:
  Turn 1: "Tell me about the Pro Plan."
  Turn 2: "What is its refund window?"

If you embed "What is its refund window?" directly, the embedding model does NOT
know what "its" refers to, so retrieval can fail!

Solution (Query Rewriting / Coreference Resolution):
  Before embedding Turn 2, ask the LLM (temperature=0.0) to rewrite the follow-up
  into a standalone question using the last few turns of chat history:
    -> "What is the refund window for the Pro Plan?"
"""

from __future__ import annotations

from src.generation.llm import LLMProvider
from src.ingestion.chunker import count_tokens

REWRITE_SYSTEM_PROMPT = """You rewrite follow-up questions into standalone search queries for a document retrieval system.

Rules:
1. Resolve pronouns ("it", "its", "that", "they", "this section") using the conversation history.
2. If the latest question is ALREADY standalone and clear, return it unchanged.
3. Do NOT answer the question.
4. Output ONLY the rewritten standalone question — no quotes, no preamble, no explanation.
"""


def format_history(
    messages: list[dict],
    max_turns: int = 6,
    max_tokens: int = 600,
) -> str:
    """Format recent chat messages into a token-budgeted transcript (newest-first fit)."""
    recent = messages[-max_turns:]
    selected_lines: list[str] = []
    used_tokens = 0

    for msg in reversed(recent):
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = " ".join(str(msg.get("content", "")).split())
        if len(content) > 400:
            content = content[:400] + "..."
        line = f"{role}: {content}"
        line_tokens = count_tokens(line)
        if used_tokens + line_tokens > max_tokens:
            break
        selected_lines.append(line)
        used_tokens += line_tokens

    selected_lines.reverse()
    return "\n".join(selected_lines)


def rewrite_query(
    question: str,
    history: list[dict],
    llm: LLMProvider,
) -> str:
    """
    Rewrite a follow-up question into a standalone retrieval query using recent history.
    Returns the original question unchanged if history is empty.
    """
    cleaned_question = question.strip()
    if not history:
        return cleaned_question

    transcript = format_history(history)
    if not transcript:
        return cleaned_question

    user_prompt = (
        f"Conversation history:\n{transcript}\n\n"
        f"Latest user question: {cleaned_question}\n\n"
        "Standalone search query:"
    )

    try:
        resp = llm.generate(
            system_prompt=REWRITE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        rewritten = resp.text.strip().strip('"').strip("'")
        return rewritten if rewritten else cleaned_question
    except Exception:
        # Never block chat if query rewriting transiently fails
        return cleaned_question
