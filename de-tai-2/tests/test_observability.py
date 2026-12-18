"""Lab 4 observability tests (C10, C11, C13, C15, C16)."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app import observability, server
from app.config import get_settings

ROOT = Path(__file__).resolve().parent.parent


class RecordingClient:
    """Stand-in for the Langfuse client that records calls."""

    def __init__(self) -> None:
        self.scores: list[dict[str, Any]] = []
        self.traces: list[dict[str, Any]] = []

    def score(self, **kwargs: Any) -> None:
        self.scores.append(kwargs)

    def trace(self, **kwargs: Any) -> Any:
        self.traces.append(kwargs)
        return self

    def get_langchain_handler(self, update_parent: bool = False) -> Any:
        return SimpleNamespace(
            update_parent=update_parent, runs={}, on_llm_end=lambda *a, **k: None
        )

    def flush(self) -> None:
        return None


@pytest.fixture()
def recorder(monkeypatch) -> RecordingClient:
    client = RecordingClient()
    monkeypatch.setattr(observability, "get_client", lambda: client)
    monkeypatch.setattr(observability, "is_reachable", lambda: True)
    return client


def test_new_trace_id_is_valid_uuid4():
    trace_id = observability.new_trace_id()
    assert uuid.UUID(trace_id).version == 4
    assert observability.is_valid_trace_id(trace_id)
    assert trace_id != observability.new_trace_id()


def test_empty_trace_id_does_not_crash(recorder):
    assert observability.log_feedback("", 1.0) is False
    assert observability.log_feedback(None, 0.0) is False  # type: ignore[arg-type]
    assert observability.log_score("not-a-uuid", "helpfulness", 1.0) is False
    assert recorder.scores == []


def test_langfuse_host_points_to_localhost():
    assert get_settings().langfuse_host == "http://localhost:3000"
    assert observability.langfuse_host() == "http://localhost:3000"


def test_feedback_writes_one_and_zero_to_the_right_trace(recorder):
    trace_id = observability.new_trace_id()
    assert observability.log_feedback(trace_id, 1.0)
    assert observability.log_feedback(trace_id, 0.0)
    assert [(s["trace_id"], s["name"], s["value"]) for s in recorder.scores] == [
        (trace_id, "helpfulness", 1.0),
        (trace_id, "helpfulness", 0.0),
    ]


def test_logging_a_score_never_waits_for_the_network(recorder, monkeypatch):
    """Judge scores are written from worker threads the graph also needs: do not block them."""
    monkeypatch.setattr(recorder, "flush", lambda: pytest.fail("log_score must not flush"))
    assert observability.log_score(observability.new_trace_id(), "faithfulness", 0.9)


def test_feedback_is_not_confirmed_when_langfuse_is_down(recorder, monkeypatch):
    monkeypatch.setattr(observability, "is_reachable", lambda: False)
    assert observability.log_feedback(observability.new_trace_id(), 1.0) is False
    assert recorder.scores == []


def test_feedback_rejects_other_values(recorder):
    with pytest.raises(ValueError):
        observability.log_feedback(observability.new_trace_id(), 0.5)


def test_callback_creates_trace_with_metadata(recorder):
    trace_id = observability.new_trace_id()
    handler = observability.get_callback(
        trace_id, "session-1", "u_abc", tags=["devmate"], metadata={"role": "manager"}
    )
    assert handler.update_parent is True
    trace = recorder.traces[0]
    assert trace["id"] == trace_id and trace["session_id"] == "session-1"
    assert trace["user_id"] == "u_abc" and trace["tags"] == ["devmate"]


def _model_call(model: str, cached: int = 0) -> LLMResult:
    """What LangChain reports after one call with 1375 prompt tokens and 24 answer tokens."""
    message = AIMessage(
        "ok",
        usage_metadata={
            "input_tokens": 1375,
            "output_tokens": 24,
            "total_tokens": 1399,
            "input_token_details": {"cache_read": cached},
        },
        response_metadata={"model_name": model},
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_cached_prompt_tokens_are_not_free():
    """Langfuse v2 drops them, so the dashboard showed a quarter less than OpenAI charges."""
    usage = observability.langfuse_usage(_model_call("gpt-4o-mini-2024-07-18", cached=1280))
    assert (usage["input"], usage["output"], usage["total"]) == (1375, 24, 1399)
    assert usage["inputCost"] == pytest.approx((95 * 0.15 + 1280 * 0.075) / 1e6)
    assert usage["totalCost"] == pytest.approx(usage["inputCost"] + 24 * 0.60 / 1e6)


def test_a_model_without_a_price_is_left_to_langfuse():
    assert observability.langfuse_usage(_model_call("some-new-model")) is None


def test_the_exact_cost_goes_to_the_call_that_ended(recorder):
    handler = observability.get_callback(observability.new_trace_id(), "s", "u")
    sent: list[dict[str, Any]] = []
    handler.runs["run-1"] = SimpleNamespace(update=lambda **kwargs: sent.append(kwargs))
    handler.on_llm_end(_model_call("gpt-4o-mini"), run_id="run-1", parent_run_id=None)
    handler.on_llm_end(_model_call("gpt-4o-mini"), run_id="unknown", parent_run_id=None)
    assert len(sent) == 1 and sent[0]["usage"]["totalCost"] > 0


def test_tracing_disabled_returns_no_callback():
    assert get_settings().langfuse_enabled is False
    assert observability.get_callback(observability.new_trace_id(), "s", "u") is None


def test_server_writes_route_taken_metadata(recorder):
    props = {"trace_id": observability.new_trace_id(), "role": "employee"}
    result = {
        "route": "rag",
        "confidence": 0.92,
        "reason": "policy question",
        "needs_clarification": False,
        "retry_count": 1,
        "sources": ["SEC-01"],
        "prompt_version": "local-v1",
    }
    server.finalize_trace(props, result, "What is the travel policy?", seconds=1.234)
    update = recorder.traces[-1]
    assert update["input"] == {"query": "What is the travel policy?"}
    assert update["metadata"]["run_seconds"] == 1.23
    assert update["id"] == props["trace_id"]
    assert update["metadata"]["route_taken"] == "rag"
    assert update["metadata"]["route_confidence"] == 0.92
    assert "route:rag" in update["tags"] and "router_prompt:local-v1" in update["tags"]


def test_docker_compose_uses_required_images():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "image: langfuse/langfuse:2" in compose
    assert "image: postgres:16-alpine" in compose
    assert "pgdata:" in compose


def test_langfuse_sdk_is_v2():
    import importlib.metadata

    assert importlib.metadata.version("langfuse").startswith("2.")


def test_time_spent_after_an_approval_is_kept_apart(recorder):
    props = {"trace_id": observability.new_trace_id(), "role": "employee", "resume": {}}
    result = {"route": "action", "confidence": 0.9, "reason": "", "needs_clarification": False}
    result |= {"retry_count": 0, "sources": [], "prompt_version": "local-v1"}
    server.finalize_trace(props, result, "Create a ticket", seconds=0.5)
    metadata = recorder.traces[-1]["metadata"]
    assert metadata["resume_seconds"] == 0.5 and "run_seconds" not in metadata
