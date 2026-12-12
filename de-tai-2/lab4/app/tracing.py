"""Tạo CallbackHandler của Langfuse cho mỗi lượt hỏi (Task 2, Task 3, Task 4.1).

TODO:
- from langfuse.callback import CallbackHandler (SDK 2.x).
- make_handler(trace_id, user_id, session_id, tags) -> CallbackHandler, trỏ về LANGFUSE_HOST.
- Trả về config cho graph: {"callbacks": [handler], "configurable": {...}}.
"""

from __future__ import annotations

import uuid


def new_trace_id() -> str:
    """Sinh trace_id dạng UUID4 cho một lượt hỏi."""
    return str(uuid.uuid4())


def make_callback_config(
    trace_id: str,
    user_id: str,
    session_id: str,
    tags: list[str],
) -> dict[str, object]:
    """Tạo config truyền vào graph.invoke. Chưa implement CallbackHandler."""
    raise NotImplementedError("TODO: build CallbackHandler config")
