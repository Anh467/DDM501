"""Factory for the chat model used by every node.

Owner: Bảo. ``LLM_PROVIDER=openai`` uses ``gpt-4o-mini`` (Langfuse has its price table, so
cost in USD is computed automatically, C14). ``LLM_PROVIDER=fake`` uses the offline model in
:mod:`app.fake_llm`, so tests and UI development work without an API key (NFR-07).
"""

from __future__ import annotations

import warnings

from langchain_core.language_models import BaseChatModel

from app.config import get_settings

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
