"""
Phase 0: Core AI Mental Model Explorer
--------------------------------------
Run this script to see the 3 building blocks of every RAG / Chat-with-Docs app:
  1. Tokenization  (how LLMs actually "read" text)
  2. Embeddings    (how text becomes numbers so we can search by meaning)
  3. LLM Calls     (temperature, system instructions, and token usage)

Setup:
  1. Copy `.env.example` to `.env` and add your GEMINI_API_KEY (or OPENAI_API_KEY).
  2. Run: python phase0_explore.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tiktoken
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
SAMPLE_DOC = Path("data/raw/sample_policy.md")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Angle-based similarity in [-1, 1]. Higher = closer in meaning."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def demo_tokenization(text: str) -> None:
    print("\n" + "=" * 60)
    print("1) TOKENIZATION (How LLMs break text into integer IDs)")
    print("=" * 60)

    enc = tiktoken.get_encoding("cl100k_base")
    token_ids = enc.encode(text)
    words = text.split()

    print(f"Characters : {len(text)}")
    print(f"Words      : {len(words)}")
    print(f"Tokens     : {len(token_ids)}  (ratio: ~{len(text) / max(len(token_ids), 1):.1f} chars/token)")

    # Peek at how individual pieces look
    preview = [enc.decode([tid]) for tid in token_ids[:15]]
    print(f"First 15 token IDs   : {token_ids[:15]}")
    print(f"First 15 token pieces: {preview}")


def get_embeddings(texts: list[str]) -> list[np.ndarray]:
    if PROVIDER == "openai":
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key.startswith("your_"):
            raise RuntimeError("Set OPENAI_API_KEY in your .env file.")
        client = OpenAI(api_key=api_key)
        model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        resp = client.embeddings.create(model=model, input=texts)
        return [np.array(item.embedding, dtype=np.float32) for item in resp.data]

    # Default: Gemini
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("Set GEMINI_API_KEY in your .env file.")
    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    resp = client.models.embed_content(model=model, contents=texts)
    return [np.array(emb.values, dtype=np.float32) for emb in resp.embeddings]


def call_llm(prompt: str, temperature: float = 0.0) -> tuple[str, dict]:
    if PROVIDER == "openai":
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key.startswith("your_"):
            raise RuntimeError("Set OPENAI_API_KEY in your .env file.")
        client = OpenAI(api_key=api_key)
        model = os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
        }
        return resp.choices[0].message.content or "", usage

    # Default: Gemini
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("Set GEMINI_API_KEY in your .env file.")
    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash")
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    meta = getattr(resp, "usage_metadata", None)
    usage = {
        "prompt_tokens": getattr(meta, "prompt_token_count", None),
        "output_tokens": getattr(meta, "candidates_token_count", None),
    }
    return resp.text or "", usage


def demo_embeddings() -> None:
    print("\n" + "=" * 60)
    print(f"2) EMBEDDINGS & COSINE SIMILARITY (provider: {PROVIDER})")
    print("=" * 60)

    sentences = [
        "Customers on the Pro Plan can get a full refund within 30 days.",
        "Can I get my money back if I cancel my Pro subscription early?",  # similar meaning, different words!
        "Receipts must be submitted using project code EXP-402.",  # related domain, different topic
        "Bananas are a great source of potassium.",  # unrelated
    ]

    vectors = get_embeddings(sentences)
    print(f"Embedding dimensions: {vectors[0].shape[0]} floats per text")
    print(f"Vector norm (length): {np.linalg.norm(vectors[0]):.4f}")
    print(f"First 6 values      : {np.round(vectors[0][:6], 4).tolist()}\n")

    query_vec = vectors[0]
    print("Cosine similarity compared to sentence #1:")
    for i, (sent, vec) in enumerate(zip(sentences, vectors)):
        score = cosine_similarity(query_vec, vec)
        print(f"  [{i}] score={score:.4f} | {sent}")


def demo_llm() -> None:
    print("\n" + "=" * 60)
    print(f"3) LLM CALL & TEMPERATURE (provider: {PROVIDER})")
    print("=" * 60)

    prompt = "Explain what an embedding vector is in one clear sentence for a beginner."
    for temp in (0.0, 0.9):
        answer, usage = call_llm(prompt, temperature=temp)
        print(f"\n[temperature={temp}]")
        print(f"Answer: {answer.strip()}")
        print(f"Usage : {usage}")


def main() -> None:
    sample_text = SAMPLE_DOC.read_text(encoding="utf-8")
    demo_tokenization(sample_text)

    try:
        demo_embeddings()
        demo_llm()
    except RuntimeError as exc:
        print("\n" + "-" * 60)
        print(f"Skipped API demos: {exc}")
        print("Next step: copy `.env.example` -> `.env`, add your API key, and re-run!")
        print("-" * 60)


if __name__ == "__main__":
    main()
