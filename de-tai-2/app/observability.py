"""Langfuse v2 tracing, metadata and feedback scores (Lab 4).

Owner: Nhật Anh (N3, N4). Implements C11-C15, FR-07 to FR-10.

* :func:`get_callback` creates the trace up front with the pre-generated UUID ``trace_id``
  (kept in ``gr.State`` by the UI) and returns a LangChain ``CallbackHandler`` bound to it, so
  every graph node appears as a nested span under that trace (C12, C15).
* :func:`update_trace` adds ``route_taken`` and the other router fields once they are known (C13).
* Token usage of ``gpt-4o-mini`` is priced by Langfuse's built-in model table (C14).
* Every public function swallows Langfuse errors: when Langfuse is down the chat keeps working
  (NFR-03). The SDK sends events from a background thread, so calls never block the request.
"""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

TRACE_NAME = "devmate_turn"
FEEDBACK_SCORE = "helpfulness"


def new_trace_id() -> str:
    """Return a new UUID4 string used as the Langfuse trace ID."""
    return str(uuid.uuid4())


def is_valid_trace_id(trace_id: str | None) -> bool:
    """Return True when ``trace_id`` is a well-formed UUID."""
    if not trace_id:
        return False
    try:
        uuid.UUID(str(trace_id))
    except ValueError:
        return False
    return True


def langfuse_host() -> str:
    """Return the configured Langfuse host (``http://localhost:3000`` by default)."""
    return get_settings().langfuse_host


@lru_cache(maxsize=1)
def get_client() -> Any | None:
    """Return the process-wide Langfuse client, or None when keys are not configured."""
    settings = get_settings()
    if not settings.langfuse_enabled:
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse client unavailable: %s", exc)
        return None


def get_callback(
    trace_id: str,
    session_id: str,
    user_id: str,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Any | None:
    """Create the trace and return a CallbackHandler that nests the graph under it.

    Args:
        trace_id: Pre-generated UUID of the trace.
        session_id: Chat session (one UUID per browser tab).
        user_id: Hashed user name of the logged-in user.
        tags: Trace tags, e.g. ``["devmate", "role:employee"]``.
        metadata: Extra trace metadata.

    Returns:
        A ``langfuse.callback.CallbackHandler`` or None when tracing is off.
    """
    client = get_client()
    if client is None or not is_valid_trace_id(trace_id):
        return None
    try:
        trace = client.trace(
            id=trace_id,
            name=TRACE_NAME,
            session_id=session_id,
            user_id=user_id,
            tags=tags or [],
            metadata=metadata or {},
        )
        return trace.get_langchain_handler(update_parent=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not create Langfuse handler: %s", exc)
        return None


def update_trace(
    trace_id: str, metadata: dict[str, Any] | None = None, tags: list[str] | None = None
) -> bool:
    """Upsert metadata and tags on an existing trace (e.g. ``route_taken``).

    Returns:
        True when the update was queued.
    """
    client = get_client()
    if client is None or not is_valid_trace_id(trace_id):
        return False
    try:
        kwargs: dict[str, Any] = {"id": trace_id, "metadata": metadata or {}}
        if tags:
            kwargs["tags"] = tags
        client.trace(**kwargs)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not update trace %s: %s", trace_id, exc)
        return False


def log_score(trace_id: str, name: str, value: float, comment: str | None = None) -> bool:
    """Attach a numeric score to a trace.

    Args:
        trace_id: Trace to score; empty or malformed IDs are ignored.
        name: Score name (``helpfulness``, ``faithfulness``, ``injection``...).
        value: Numeric value.
        comment: Optional explanation.

    Returns:
        True when the score was queued, False otherwise (never raises).
    """
    client = get_client()
    if client is None or not is_valid_trace_id(trace_id):
        return False
    try:
        client.score(
            trace_id=trace_id, name=name, value=float(value), data_type="NUMERIC", comment=comment
        )
        client.flush()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not log score %s on %s: %s", name, trace_id, exc)
        return False


def log_feedback(trace_id: str, value: float, comment: str | None = None) -> bool:
    """Record 👍 (1.0) / 👎 (0.0) as the ``helpfulness`` score of a trace (C15, FR-10)."""
    if value not in (0.0, 1.0):
        raise ValueError("feedback must be 1.0 (👍) or 0.0 (👎)")
    return log_score(trace_id, FEEDBACK_SCORE, value, comment)


def log_blocked_input(trace_id: str, session_id: str, user_id: str, text: str, reason: str) -> bool:
    """Create a trace for an input blocked by the guardrails and score ``injection = 1``."""
    client = get_client()
    if client is None or not is_valid_trace_id(trace_id):
        return False
    try:
        client.trace(
            id=trace_id,
            name="blocked_input",
            session_id=session_id,
            user_id=user_id,
            input={"query": text},
            output={"blocked": True, "reason": reason},
            tags=["devmate", "guardrail:injection"],
            metadata={"route_taken": "blocked"},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not log blocked input: %s", exc)
        return False
    return log_score(trace_id, "injection", 1.0, reason)


def flush() -> None:
    """Send queued events now (call before the process exits)."""
    client = get_client()
    if client is not None:
        try:
            client.flush()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse flush failed: %s", exc)
