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
  retry_count, prompt_version, action, pending_action and trace_id; or ``RUN_ERROR``.

Action Agent approval (FR-18): when a turn pauses before creating a Jira ticket, the run ends
with ``result.pending_action`` (the ticket preview) and the confirmation text. The client
answers with a new request on the same thread whose ``forwardedProps.resume`` is
``{"approved": true | false}``; no user message is needed for that request.

Admin endpoints (called by the Gradio Admin tab, which checks the role): ``GET /admin/sources``,
``POST /admin/upload`` (PDF / Word / text, ``access`` = all | manager) and ``POST /admin/sync``
(Jira + Confluence).

Who may do what: the chat server proves itself with ``Authorization: Bearer <AGENT_TOKEN>``. Only
then are ``role`` and ``userId`` believed and ``/admin/*`` open. A request without a token is
answered with employee rights; a wrong token gets 401. Personal data is masked and injection
attempts are refused here as well, whoever the caller is.

Why not ``ag_ui_langgraph.LangGraphAgent``: its config is fixed when the agent is created, so
it cannot attach a per-request Langfuse callback (trace_id, user_id), it reports nodes as
``STEP_*`` instead of tool calls, and it keeps per-run state on the instance. This module uses
the same protocol package (``ag-ui-protocol``: event models and ``EventEncoder``) and maps
LangGraph events itself, as planned in the risk table of the requirements.

Run: ``python -m app.server`` or ``uvicorn app.server:app --port 8000``.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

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
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app import database, guardrails
from app.atlassian import AtlassianError
from app.config import get_settings
from app.graph import (
    WRITE_TOOLS,
    build_config,
    build_inputs,
    build_resume,
    get_graph,
    turn_result,
)
from app.loaders import (
    SUPPORTED_SUFFIXES,
    UnsupportedDocumentError,
    read_document,
    safe_filename,
)

logger = logging.getLogger(__name__)

# Graph nodes reported to the UI as tool calls, with a human-readable status.
STATUS_NODES: dict[str, str] = {
    "router": "Định tuyến câu hỏi",
    "retrieve": "Tìm tài liệu nội bộ",
    "grade_documents": "Chấm độ liên quan của tài liệu",
    "rewrite_query": "Viết lại câu hỏi và tìm lại",
    "plan_action": "Lập kế hoạch hành động Jira",
    "run_action": "Thực hiện trên Jira",
}
# Nodes whose LLM tokens are streamed to the user as the answer.
ANSWER_NODES = frozenset({"general_agent", "rag_agent", "clarify", "run_action"})
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Ingest the handbook and documents at startup, then sync Jira/Confluence in background."""
    try:
        database.ingest()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ingest at startup failed: %s", exc)
    tasks = [
        asyncio.create_task(asyncio.to_thread(safe_sync)),
        asyncio.create_task(periodic_sync(get_settings().atlassian_sync_minutes)),
    ]
    yield
    for task in tasks:
        task.cancel()


_sync_lock = threading.Lock()


def run_sync(sources: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Sync Jira/Confluence into the knowledge base, one sync at a time.

    The startup sync, the periodic sync, the admin button and the refresh after a created
    ticket can overlap; the lock keeps them from writing the same source concurrently.
    """
    with _sync_lock:
        if sources is None:
            return database.sync_atlassian()
        return database.sync_atlassian(sources=sources)


def safe_sync(sources: tuple[str, ...] | None = None) -> None:
    """:func:`run_sync` for background use: failures are logged, never raised."""
    try:
        run_sync(sources)
    except Exception as exc:  # noqa: BLE001 - Jira/Confluence must never block the chat
        logger.warning("Jira/Confluence sync failed: %s", exc)


async def periodic_sync(minutes: int) -> None:
    """Re-sync Jira/Confluence every ``minutes`` minutes (``ATLASSIAN_SYNC_MINUTES``, 0 = off)."""
    if minutes <= 0:
        return
    while True:
        await asyncio.sleep(minutes * 60)
        await asyncio.to_thread(safe_sync)


app = FastAPI(title="DevMate Agent API", version="1.0.0", lifespan=lifespan)


def caller_is_trusted(request: Request) -> bool:
    """Whether the request carries the token shared with the chat server (``AGENT_TOKEN``).

    Returns:
        False when no token was sent: the caller then has employee rights only.

    Raises:
        HTTPException: 401 when a token was sent but it is not the right one.
    """
    header = request.headers.get("authorization", "")
    if not header:
        return False
    token = get_settings().agent_token
    if token and hmac.compare_digest(header.encode(), f"Bearer {token}".encode()):
        return True
    raise HTTPException(status_code=401, detail="invalid token")


def require_trusted_caller(request: Request) -> None:
    """Dependency of the ``/admin/*`` endpoints: only the chat server may call them."""
    if not caller_is_trusted(request):
        raise HTTPException(status_code=401, detail="missing token")


_resume_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def resume_lock(session_id: str) -> asyncio.Lock:
    """One lock per session, so two clicks on Confirm cannot run the same plan twice."""
    lock = _resume_locks.get(session_id)
    if lock is None:
        lock = _resume_locks[session_id] = asyncio.Lock()
    return lock


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def request_props(run_input: RunAgentInput) -> dict[str, Any]:
    """Merge DevMate fields sent at the top level or in ``forwardedProps`` (snake_case keys).

    Args:
        run_input: Parsed AG-UI request.

    Returns:
        ``trace_id``, ``session_id``, ``role``, ``user_id`` with defaults filled in, and
        ``resume`` (``{"approved": bool}`` or None).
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
        "resume": props["resume"] if isinstance(props.get("resume"), dict) else None,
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


def log_blocked(props: dict[str, Any], query: str, reason: str) -> None:
    """Trace an input refused by the guardrails, when tracing is available."""
    module = _observability()
    if module is not None:
        module.log_blocked_input(
            props["trace_id"], props["session_id"], props["user_id"], query, reason
        )


def finalize_trace(
    props: dict[str, Any], result: dict[str, Any], query: str = "", seconds: float | None = None
) -> None:
    """Write ``route_taken`` & co. on the trace once the route is known (C13, FR-12, FR-15).

    ``query`` is written as the trace input: the resumed half of an approval would otherwise
    replace the question by ``{"resume": ...}``. ``seconds`` is the processing time of this run;
    the two halves of an approval are stored apart, so the wait for the user is never counted.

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
    if result.get("route") == "action":
        action = result.get("action") or {}
        pending = result.get("pending_action") or {}
        metadata["action_tool"] = action.get("tool") or pending.get("tool")
        metadata["action_status"] = "awaiting_approval" if pending else action.get("status")
        if action.get("key"):
            metadata["jira_key"] = action["key"]
    if seconds is not None:
        key = "run_seconds" if props.get("resume") is None else "resume_seconds"
        metadata[key] = round(seconds, 2)
    tags = [
        "devmate",
        f"role:{props['role']}",
        f"route:{result['route']}",
        f"router_prompt:{result['prompt_version']}",
    ]
    try:
        module.update_trace(props["trace_id"], metadata=metadata, tags=tags, query=query)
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
    if node == "plan_action":
        plan = out.get("action_plan") or {}
        keys = ("tool", "issue_key", "summary", "issue_type", "estimate_days", "story_points")
        return {k: plan.get(k) for k in keys} | {"error": bool(plan.get("error"))}
    if node == "run_action":
        return dict(out.get("action") or {})
    return {}


def _chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


async def stream_run(
    run_input: RunAgentInput, graph: Any | None = None, trusted: bool = False
) -> AsyncIterator[Any]:
    """Run the graph for one request and yield AG-UI events.

    Args:
        run_input: AG-UI request.
        graph: Compiled graph (tests); defaults to the shared one.
        trusted: Believe the role and user of the request (see :func:`caller_is_trusted`).

    Yields:
        AG-UI event models, in protocol order. The text is streamed as the model writes it; the
        authoritative answer is ``result.response`` of ``RUN_FINISHED``.
    """
    app_graph = graph or get_graph()
    props = request_props(run_input)
    if not trusted:
        props.update(role=database.normalize_role(None), user_id="anonymous")
    thread_id, run_id = run_input.thread_id, run_input.run_id
    yield RunStartedEvent(thread_id=thread_id, run_id=run_id)

    query = guardrails.mask_pii(last_user_text(run_input))
    resume = props["resume"]
    if not query and resume is None:
        yield RunErrorEvent(message="Câu hỏi trống / empty message.", code="EMPTY_MESSAGE")
        return
    if injection := guardrails.find_injection(query):
        log_blocked(props, query, injection)
        yield RunErrorEvent(
            message=f"Yêu cầu bị chặn / blocked by guardrail: “{injection}”.",
            code="BLOCKED_INPUT",
        )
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

    def start_text() -> Any | None:
        nonlocal started
        if started:
            return None
        started = True
        return TextMessageStartEvent(message_id=message_id, role="assistant")

    # a second confirmation waits here, then finds nothing left to confirm
    lock = resume_lock(props["session_id"]) if resume is not None else None
    if lock is not None:
        await lock.acquire()
    started_at = time.perf_counter()
    try:
        if resume is not None:
            snapshot = await app_graph.aget_state(config)
            if not snapshot.next:
                yield RunErrorEvent(
                    message="Không có hành động nào đang chờ xác nhận / nothing to confirm.",
                    code="NOTHING_TO_RESUME",
                )
                return
            query = snapshot.values.get("query", "")
            inputs: Any = build_resume(bool(resume.get("approved")))
        else:
            inputs = build_inputs(query, props["role"])
        async for event in app_graph.astream_events(inputs, config, version="v2"):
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

            if kind == "on_chain_end" and is_node_run and event["run_id"] in open_steps:
                call_id = open_steps.pop(event["run_id"])
                yield ToolCallEndEvent(tool_call_id=call_id)
                result = _step_result(node, event["data"].get("output"))
                yield ToolCallResultEvent(
                    message_id=str(uuid.uuid4()),
                    tool_call_id=call_id,
                    content=json.dumps(result, ensure_ascii=False),
                )

            if kind == "on_chat_model_stream" and node in ANSWER_NODES:
                delta = _chunk_text(event["data"].get("chunk"))
                if delta:
                    if opening := start_text():
                        yield opening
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
                    if opening := start_text():
                        yield opening
                    streamed += remainder
                    yield TextMessageContentEvent(message_id=message_id, delta=remainder)

        state = await app_graph.aget_state(config)
        result = {**turn_result(state), "trace_id": props["trace_id"]}
        if result["pending_action"] and result["response"]:
            # paused before creating a ticket: send the confirmation question as the answer
            if opening := start_text():
                yield opening
            yield TextMessageContentEvent(message_id=message_id, delta=result["response"])
        if started:
            yield TextMessageEndEvent(message_id=message_id)
        finalize_trace(props, result, query, seconds=time.perf_counter() - started_at)
        action = result.get("action") or {}
        if action.get("status") == "done" and action.get("tool") in WRITE_TOOLS:
            # index the created / changed / deleted ticket now, not at the next periodic sync
            asyncio.create_task(asyncio.to_thread(safe_sync, (database.SOURCE_JIRA,)))
        if result["route"] == "rag" and not result["needs_clarification"] and callbacks:
            schedule_judge(props["trace_id"], query, state.values.get("context", ""), result)
        yield RunFinishedEvent(thread_id=thread_id, run_id=run_id, result=result)
    except Exception as exc:  # noqa: BLE001 - report every failure as RUN_ERROR (FR-06)
        logger.exception("Run %s failed", run_id)
        yield RunErrorEvent(message=friendly_error(exc), code=type(exc).__name__)
    finally:
        if lock is not None:
            lock.release()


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
    trusted = caller_is_trusted(request)

    async def body() -> AsyncIterator[str]:
        async for event in stream_run(run_input, trusted=trusted):
            yield encoder.encode(event)

    return StreamingResponse(body(), media_type=encoder.get_content_type())


@app.get("/admin/sources", dependencies=[Depends(require_trusted_caller)])
def admin_sources() -> dict[str, Any]:
    """Chunks per source in the knowledge base and the Jira/Confluence mode."""
    settings = get_settings()
    return {
        "sources": database.list_sources(),
        "atlassian_mode": "cloud" if settings.atlassian_enabled else "mock",
        "atlassian_url": settings.atlassian_url,
        "jira_project": settings.jira_project_key,
        "confluence_spaces": list(settings.confluence_spaces),
        "confluence_manager_spaces": list(settings.confluence_manager_spaces),
    }


@app.post("/admin/sync", dependencies=[Depends(require_trusted_caller)])
async def admin_sync() -> dict[str, Any]:
    """Sync Jira issues and Confluence pages into the knowledge base now."""
    try:
        return await asyncio.to_thread(run_sync)
    except AtlassianError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/admin/upload", dependencies=[Depends(require_trusted_caller)])
async def admin_upload(
    files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI dependency declaration
    access: str = Form("all"),
) -> dict[str, Any]:
    """Save PDF / Word / text files into ``DOCS_DIR`` and index them.

    ``access=manager`` stores the files under ``manager/`` so only managers and admins can
    retrieve them. Each file is reported separately; one bad file does not stop the others. A
    file is read before it is stored, so an unreadable one never replaces a good one.
    """
    if access not in (database.ACCESS_ALL, database.ACCESS_MANAGER):
        raise HTTPException(status_code=400, detail="access must be 'all' or 'manager'")
    folder = get_settings().docs_dir / ("manager" if access == database.ACCESS_MANAGER else "")
    folder.mkdir(parents=True, exist_ok=True)
    report = []
    for upload in files:
        name = safe_filename(upload.filename or "document")
        if not name.lower().endswith(SUPPORTED_SUFFIXES):
            report.append({"file": name, "ok": False, "error": "unsupported file type"})
            continue
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            report.append({"file": name, "ok": False, "error": "file larger than 20 MB"})
            continue
        try:
            with tempfile.TemporaryDirectory() as draft_folder:
                draft = Path(draft_folder) / name
                draft.write_bytes(data)
                await asyncio.to_thread(read_document, draft)
        except UnsupportedDocumentError as exc:
            report.append({"file": name, "ok": False, "error": str(exc)})
            continue
        path = folder / name
        path.write_bytes(data)
        result = await asyncio.to_thread(database.ingest_file, path)
        report.append({"file": name, "ok": True, **result})
    return {"files": report}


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
    if not settings.agent_token:
        logger.warning("AGENT_TOKEN is not set: every caller is treated as an employee.")
    uvicorn.run("app.server:app", host=settings.server_host, port=settings.server_port)


if __name__ == "__main__":
    main()
