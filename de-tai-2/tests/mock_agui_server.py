"""Mock AG-UI backend emitting a canned event sequence (contract 8.1).

Owner: Nhật Anh (N10). Lets the Gradio UI be developed and tested without the real graph.

Run standalone: ``python tests/mock_agui_server.py`` (port 8001), then
``AGENT_URL=http://localhost:8001/agent python main.py --ui-only``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI(title="Mock AG-UI server")


def canned_events(text: str, thread_id: str = "t", run_id: str = "r") -> list[dict[str, Any]]:
    """Return the events of one run; questions containing "policy" take the RAG route."""
    rag = "policy" in text.lower() or "chính sách" in text.lower()
    message_id = str(uuid.uuid4())
    steps = ["router", "retrieve", "grade_documents"] if rag else ["router"]
    events: list[dict[str, Any]] = [{"type": "RUN_STARTED", "threadId": thread_id, "runId": run_id}]
    for step in steps:
        call_id = f"{step}-{uuid.uuid4()}"
        events += [
            {"type": "TOOL_CALL_START", "toolCallId": call_id, "toolCallName": step},
            {"type": "TOOL_CALL_ARGS", "toolCallId": call_id, "delta": json.dumps({"query": text})},
            {"type": "TOOL_CALL_END", "toolCallId": call_id},
        ]
    answer = "The per diem is $150 per day [SEC-01]." if rag else "Hello from the mock agent!"
    events.append({"type": "TEXT_MESSAGE_START", "messageId": message_id, "role": "assistant"})
    events += [
        {"type": "TEXT_MESSAGE_CONTENT", "messageId": message_id, "delta": word + " "}
        for word in answer.split()
    ]
    events.append({"type": "TEXT_MESSAGE_END", "messageId": message_id})
    route = "rag" if rag else "general"
    result = {
        "route": route,
        "confidence": 0.9,
        "reason": "mock",
        "sources": ["SEC-01"] if rag else [],
    }
    events.append(
        {"type": "RUN_FINISHED", "threadId": thread_id, "runId": run_id, "result": result}
    )
    return events


def _sse(events: list[dict[str, Any]]) -> Iterator[str]:
    for event in events:
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.post("/agent")
async def agent(request: Request) -> StreamingResponse:
    """Stream the canned events for the last user message."""
    body = await request.json()
    text = next((m["content"] for m in reversed(body["messages"]) if m["role"] == "user"), "")
    events = canned_events(text, body.get("threadId", "t"), body.get("runId", "r"))
    return StreamingResponse(_sse(events), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
