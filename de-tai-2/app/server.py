"""FastAPI backend exposing the graph as an AG-UI endpoint over HTTP SSE (FR-24).

Owner: Bảo (B10).

``POST /agent`` accepts an AG-UI ``RunAgentInput``. Besides the standard fields, the caller
sends ``traceId``, ``sessionId``, ``role`` and ``userId`` either at the top level or inside
``forwardedProps``. The response is a stream of AG-UI events:

* ``RUN_STARTED``
* ``TOOL_CALL_START`` / ``TOOL_CALL_ARGS`` / ``TOOL_CALL_END`` / ``TOOL_CALL_RESULT`` for each
  step: ``router``, ``retrieve``, ``grade_documents``, ``rewrite_query`` (tool status, FR-25)
* ``TEXT_MESSAGE_START`` / ``TEXT_MESSAGE_CONTENT`` (token by token) / ``TEXT_MESSAGE_END``
* ``RUN_FINISHED`` whose ``result`` carries route, label, confidence, reason, sources,
  retry_count, prompt_version and trace_id; or ``RUN_ERROR`` with a readable message.

Why not ``ag_ui_langgraph.LangGraphAgent``: its config is fixed when the agent is created, so
it cannot attach a per-request Langfuse callback (trace_id, user_id), it reports nodes as
``STEP_*`` instead of tool calls, and it keeps per-run state on the instance. This module uses
the same protocol package (``ag-ui-protocol``: event models and ``EventEncoder``) and maps
LangGraph events itself, as planned in the risk table of the requirements.

Run: ``python -m app.server`` or ``uvicorn app.server:app --port 8000``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ag_ui.core import (
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from app import database
from app.config import get_settings
from app.graph import build_config, build_inputs, get_graph, result_from_state

logger = logging.getLogger(__name__)

# Graph nodes reported to the UI as tool calls, with a human-readable status.
STATUS_NODES: dict[str, str] = {
    "router": "Định tuyến câu hỏi",
    "retrieve": "Tìm tài liệu nội bộ",
    "grade_documents": "Chấm độ liên quan của tài liệu",
    "rewrite_query": "Viết lại câu hỏi và tìm lại",
}
# Nodes whose LLM tokens are streamed to the user as the answer.
ANSWER_NODES = frozenset({"general_agent", "rag_agent", "clarify"})


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Ingest the handbook at startup so the first question is fast (idempotent)."""
    try:
        database.ingest()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ingest at startup failed: %s", exc)
    yield


app = FastAPI(title="DevMate Agent API", version="1.0.0", lifespan=lifespan)


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def request_props(run_input: RunAgentInput) -> dict[str, Any]:
    """Merge DevMate fields sent at the top level or in ``forwardedProps`` (snake_case keys).

    Args:
        run_input: Parsed AG-UI request.

    Returns:
        ``trace_id``, ``session_id``, ``role`` and ``user_id`` with defaults filled in.
    """
    props: dict[str, Any] = {}
    for source in (run_input.model_extra or {}, run_input.forwarded_props or {}):
        if isinstance(source, dict):
            props.update({_snake(k): v for k, v in source.items()})
    return {
        "trace_id": str(props.get("trace_id") or uuid.uuid4()),
        "session_id": str(props.get("session_id") or run_input.thread_id),
        "role": database.normalize_role(props.get("role")),
        "user_id": str(props.get("user_id") or "anonymous"),
    }


def last_user_text(run_input: RunAgentInput) -> str:
    """Return the text of the last user message of the request (empty string if none)."""
    for message in reversed(run_input.messages):
        if getattr(message, "role", None) != "user":
            continue
        content = message.content
        if isinstance(content, str):
            return content.strip()
        parts = [getattr(p, "text", "") for p in content if getattr(p, "type", "") == "text"]
        return " ".join(parts).strip()
    return ""


def _observability() -> Any | None:
    """Import Nhật Anh's observability module if it exists; tracing is optional (NFR-03)."""
    try:
        from app import observability
    except Exception as exc:  # noqa: BLE001
        logger.warning("Observability disabled: %s", exc)
        return None
    return observability


def build_callbacks(props: dict[str, Any], tags: list[str]) -> list[Any]:
    """Create the Langfuse callback for this request, or nothing if tracing is unavailable."""
    module = _observability()
    if module is None or not hasattr(module, "get_callback"):
        return []
    try:
        handler = module.get_callback(
            trace_id=props["trace_id"],
            session_id=props["session_id"],
            user_id=props["user_id"],
            tags=tags,
            metadata={"role": props["role"]},
        )
    except Exception as exc:  # noqa: BLE001 - never fail the chat because of tracing
        logger.warning("Could not create Langfuse callback: %s", exc)
        return []
    return [handler] if handler is not None else []


def finalize_trace(props: dict[str, Any], result: dict[str, Any]) -> None:
    """Write ``route_taken`` & co. on the trace once the route is known (C13, FR-12, FR-15).

    Uses ``observability.update_trace(trace_id, metadata, tags)`` when Nhật Anh's module
    provides it; otherwise the same values are still available in ``RUN_FINISHED``.
    """
    module = _observability()
    if module is None or not hasattr(module, "update_trace"):
        return
    metadata = {
        "route_taken": result["route"],
        "route_confidence": result["confidence"],
        "route_reason": result["reason"],
        "needs_clarification": result["needs_clarification"],
        "retry_count": result["retry_count"],
        "sources": result["sources"],
        "router_prompt_version": result["prompt_version"],
        "role": props["role"],
    }
    tags = [
        "devmate",
        f"role:{props['role']}",
        f"route:{result['route']}",
        f"router_prompt:{result['prompt_version']}",
    ]
    try:
        module.update_trace(props["trace_id"], metadata=metadata, tags=tags)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not update trace metadata: %s", exc)


_background: set[asyncio.Task[Any]] = set()


def schedule_judge(trace_id: str, query: str, context: str, result: dict[str, Any]) -> None:
    """Score faithfulness of a RAG answer in the background, after the stream ends (FR-16)."""
    from app.judge import score_turn_faithfulness

    task = asyncio.create_task(
        asyncio.to_thread(score_turn_faithfulness, trace_id, query, context, result["response"])
    )
    _background.add(task)
    task.add_done_callback(_background.discard)


def _node_of(event: dict[str, Any]) -> str:
    return str(event.get("metadata", {}).get("langgraph_node", ""))


def _step_args(node: str, data: Any) -> dict[str, Any]:
    state = data if isinstance(data, dict) else {}
    if node in ("retrieve", "rewrite_query"):
        return {"query": state.get("search_query") or state.get("query", "")}
    return {"query": state.get("query", "")}


def _step_result(node: str, output: Any) -> dict[str, Any]:
    out = output if isinstance(output, dict) else {}
    if node == "router":
        keys = ("route", "confidence", "reason", "needs_clarification", "prompt_version")
        return {k: out.get(k) for k in keys}
    if node == "retrieve":
        return {"retrieved": [d.get("section_id") for d in out.get("documents", [])]}
    if node == "grade_documents":
        return {"relevant": [d.get("section_id") for d in out.get("relevant_documents", [])]}
    if node == "rewrite_query":
        return {"search_query": out.get("search_query"), "retry_count": out.get("retry_count")}
    return {}


def _chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


async def stream_run(run_input: RunAgentInput, graph: Any | None = None) -> AsyncIterator[Any]:
    """Run the graph for one request and yield AG-UI events.

    Args:
        run_input: AG-UI request.
        graph: Compiled graph (tests); defaults to the shared one.

    Yields:
        AG-UI event models, in protocol order.
    """
    app_graph = graph or get_graph()
    props = request_props(run_input)
    thread_id, run_id = run_input.thread_id, run_input.run_id
    yield RunStartedEvent(thread_id=thread_id, run_id=run_id)

    query = last_user_text(run_input)
    if not query:
        yield RunErrorEvent(message="Câu hỏi trống / empty message.", code="EMPTY_MESSAGE")
        return

    tags = ["devmate", f"role:{props['role']}"]
    callbacks = build_callbacks(props, tags)
    config = build_config(
        props["session_id"],
        callbacks=callbacks,
        metadata={"role": props["role"], "user_id": props["user_id"]},
        tags=tags,
    )
    message_id = str(uuid.uuid4())
    streamed = ""  # answer text already sent to the client
    started = False
    open_steps: dict[str, str] = {}

    try:
        async for event in app_graph.astream_events(
            build_inputs(query, props["role"]), config, version="v2"
        ):
            kind, name, node = event["event"], event.get("name", ""), _node_of(event)
            is_node_run = name == node  # the node itself, not a runnable inside it

            if kind == "on_chain_start" and is_node_run and node in STATUS_NODES:
                call_id = f"{node}-{event['run_id']}"
                open_steps[event["run_id"]] = call_id
                yield ToolCallStartEvent(
                    tool_call_id=call_id, tool_call_name=node, parent_message_id=message_id
                )
                args = _step_args(node, event["data"].get("input"))
                yield ToolCallArgsEvent(
                    tool_call_id=call_id, delta=json.dumps(args, ensure_ascii=False)
                )

            elif kind == "on_chain_end" and is_node_run and event["run_id"] in open_steps:
                call_id = open_steps.pop(event["run_id"])
                yield ToolCallEndEvent(tool_call_id=call_id)
                result = _step_result(node, event["data"].get("output"))
                yield ToolCallResultEvent(
                    message_id=str(uuid.uuid4()),
                    tool_call_id=call_id,
                    content=json.dumps(result, ensure_ascii=False),
                )

            elif kind == "on_chat_model_stream" and node in ANSWER_NODES:
                delta = _chunk_text(event["data"].get("chunk"))
                if delta:
                    if not started:
                        started = True
                        yield TextMessageStartEvent(message_id=message_id, role="assistant")
                    streamed += delta
                    yield TextMessageContentEvent(message_id=message_id, delta=delta)

            elif kind == "on_chain_end" and is_node_run and node in ANSWER_NODES:
                # Text that was not produced by a streaming LLM call: canned refusal,
                # clarification, or the sources footer appended to the RAG answer.
                output = event["data"].get("output") or {}
                response = output.get("response", "") if isinstance(output, dict) else ""
                remainder = response[len(streamed) :] if response.startswith(streamed) else ""
                if not streamed and not remainder:
                    remainder = response
                if remainder:
                    if not started:
                        started = True
                        yield TextMessageStartEvent(message_id=message_id, role="assistant")
                    streamed += remainder
                    yield TextMessageContentEvent(message_id=message_id, delta=remainder)

        if started:
            yield TextMessageEndEvent(message_id=message_id)
        state = await app_graph.aget_state(config)
        result = {**result_from_state(state.values), "trace_id": props["trace_id"]}
        finalize_trace(props, result)
        if result["route"] == "rag" and not result["needs_clarification"] and callbacks:
            schedule_judge(props["trace_id"], query, state.values.get("context", ""), result)
        yield RunFinishedEvent(thread_id=thread_id, run_id=run_id, result=result)
    except Exception as exc:  # noqa: BLE001 - report every failure as RUN_ERROR (FR-06)
        logger.exception("Run %s failed", run_id)
        yield RunErrorEvent(message=friendly_error(exc), code=type(exc).__name__)


def friendly_error(exc: Exception) -> str:
    """Turn provider errors into a short message the UI can show."""
    name = type(exc).__name__
    if "Authentication" in name:
        return "OpenAI API key không hợp lệ / invalid OpenAI API key."
    if "RateLimit" in name:
        return "Đã vượt giới hạn gọi API, thử lại sau / rate limit reached, try again later."
    if "Connection" in name or "Timeout" in name:
        return "Không kết nối được tới LLM / cannot reach the LLM provider."
    return f"Lỗi hệ thống / internal error: {name}: {exc}"


@app.post("/agent")
async def agent_endpoint(run_input: RunAgentInput, request: Request) -> StreamingResponse:
    """AG-UI endpoint: stream the events of one chat turn as Server-Sent Events."""
    encoder = EventEncoder(accept=request.headers.get("accept"))

    async def body() -> AsyncIterator[str]:
        async for event in stream_run(run_input):
            yield encoder.encode(event)

    return StreamingResponse(body(), media_type=encoder.get_content_type())


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check with the active providers."""
    settings = get_settings()
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "model": settings.model_name,
        "status_nodes": STATUS_NODES,
    }


def main() -> None:
    """Run the backend with uvicorn."""
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.server:app", host=settings.server_host, port=settings.server_port)


if __name__ == "__main__":
    main()
