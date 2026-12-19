"""Factory for the chat model used by every node.

Owner: Bảo. ``LLM_PROVIDER=openai`` uses ``gpt-4o-mini`` (Langfuse has its price table, so
cost in USD is computed automatically, C14). ``LLM_PROVIDER=fake`` uses the offline model in
:mod:`app.fake_llm`, so tests and UI development work without an API key (NFR-07).
"""

from __future__ import annotations

import warnings
from typing import Any

from langchain_core.language_models import BaseChatModel

from app.config import get_settings

# USD per 1M tokens: input, repeated (cached) input, output. OpenAI pricing page, 2026-12-18.
PRICES = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-6-luna": (0.10, 0.01, 0.50),
}
# These models refuse every temperature but their own default, so none is sent to them.
_DEFAULT_TEMPERATURE_ONLY = ("gpt-6",)
# The OpenAI SDK warns on every structured answer although the value is right. With one router, up
# to eight grader and one judge call per question, that buries the warnings that matter.
_PARSED_FIELD_WARNING = (
    r"Pydantic serializer warnings:\s+PydanticSerializationUnexpectedValue\(Expected `none`"
    r".*field_name='parsed'"
)


def get_chat_model(name: str = "") -> BaseChatModel:
    """Return a chat model with streaming and token usage enabled.

    Args:
        name: Model to use instead of ``MODEL_NAME`` (experiment E4 compares several).

    Returns:
        The OpenAI model, or the offline model when ``LLM_PROVIDER=fake``.
    """
    settings = get_settings()
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        warnings.filterwarnings("ignore", message=_PARSED_FIELD_WARNING, category=UserWarning)
        model = name or settings.model_name
        fixed = model.startswith(_DEFAULT_TEMPERATURE_ONLY)
        return ChatOpenAI(
            model=model,
            temperature=None if fixed else settings.temperature,
            api_key=settings.openai_api_key,
            streaming=True,
            stream_usage=True,  # token counts are needed for cost tracking while streaming
            timeout=30,
            max_retries=2,
        )
    from app.fake_llm import FakeChatModel

    return FakeChatModel()


def price_of(model: str) -> tuple[float, float, float] | None:
    """Return the price of a model; dated names like ``gpt-4o-mini-2024-07-18`` work too."""
    key = next((k for k in sorted(PRICES, key=len, reverse=True) if model.startswith(k)), None)
    return PRICES[key] if key else None


def cost_usd(model: str, usage: dict[str, Any]) -> tuple[float, float] | None:
    """Cost in USD of the prompt and of the answer.

    Args:
        model: Model name as the API returns it.
        usage: LangChain ``usage_metadata`` of one call, or the sum of several.

    Returns:
        Input and output cost, or None when the price of the model is unknown.
    """
    price = price_of(model)
    if price is None:
        return None
    full, reduced, output = price
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
    prompt = (usage.get("input_tokens", 0) - cached) * full + cached * reduced
    return prompt / 1e6, usage.get("output_tokens", 0) * output / 1e6
