"""
LLM Providers (Pluggable Interface with Streaming & Usage Logging)
------------------------------------------------------------------
Matches the pluggable provider abstraction in Phase 2 (`EmbeddingProvider`, `VectorStore`).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from src import config


@dataclass(slots=True)
class LLMResponse:
    """Normalized LLM output with latency and token usage metadata."""

    text: str
    provider: str
    model: str
    prompt_tokens: int | None
    output_tokens: int | None
    latency_ms: int


class LLMProvider(ABC):
    """Abstract base class for chat/completion models."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Generate a complete response in one call."""

    @abstractmethod
    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        """Yield text chunks as soon as the model produces them."""


class GeminiLLMProvider(LLMProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        from google import genai

        key = api_key or config.GEMINI_API_KEY
        if not key or key.startswith("your_"):
            raise RuntimeError("Set GEMINI_API_KEY in doc-chat/.env before calling the LLM.")
        self.client = genai.Client(api_key=key)
        self.provider_name = "gemini"
        self.model_name = model or config.GEMINI_LLM_MODEL

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        from google.genai import types

        t0 = time.perf_counter()
        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        meta = getattr(resp, "usage_metadata", None)
        return LLMResponse(
            text=(resp.text or "").strip(),
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=getattr(meta, "prompt_token_count", None),
            output_tokens=getattr(meta, "candidates_token_count", None),
            latency_ms=latency_ms,
        )

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        from google.genai import types

        stream_resp = self.client.models.generate_content_stream(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        for chunk in stream_resp:
            if chunk.text:
                yield chunk.text


class OpenAILLMProvider(LLMProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        from openai import OpenAI

        key = api_key or config.OPENAI_API_KEY
        if not key or key.startswith("your_"):
            raise RuntimeError("Set OPENAI_API_KEY in doc-chat/.env before calling the LLM.")
        self.client = OpenAI(api_key=key)
        self.provider_name = "openai"
        self.model_name = model or config.OPENAI_LLM_MODEL

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = resp.usage
        return LLMResponse(
            text=(resp.choices[0].message.content or "").strip(),
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            latency_ms=latency_ms,
        )

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        stream_resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            stream=True,
        )
        for chunk in stream_resp:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta


def get_llm_provider(provider: str | None = None) -> LLMProvider:
    """Factory returning the configured LLMProvider."""
    name = (provider or config.LLM_PROVIDER).strip().lower()
    if name == "openai":
        return OpenAILLMProvider()
    if name == "gemini":
        return GeminiLLMProvider()
    raise ValueError(f"Unsupported LLM provider: '{name}'. Use 'gemini' or 'openai'.")
