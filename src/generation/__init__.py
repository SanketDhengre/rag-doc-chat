"""Generation layer: pluggable LLM providers, grounded prompts, and citations."""

from .llm import (
    GeminiLLMProvider,
    LLMProvider,
    LLMResponse,
    OpenAILLMProvider,
    get_llm_provider,
)
from .prompts import (
    DEFAULT_REFUSAL_MESSAGE,
    ChatMode,
    PinnedDocument,
    build_context_block,
    build_prompts,
)

__all__ = [
    "LLMResponse",
    "LLMProvider",
    "GeminiLLMProvider",
    "OpenAILLMProvider",
    "get_llm_provider",
    "ChatMode",
    "PinnedDocument",
    "DEFAULT_REFUSAL_MESSAGE",
    "build_context_block",
    "build_prompts",
]
