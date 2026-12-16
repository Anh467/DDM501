"""Action Agent (FR-17) with human approval (FR-18), over the graph and the AG-UI backend."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import server
from app.atlassian import AtlassianError, AtlassianMock
from app.config import get_settings
from app.fake_llm import FakeChatModel
from app.graph import build_graph, route_label, run_query
from app.router import keyword_classify
from tests.test_integrations import make_docx


@pytest.fixture()
def jira(tmp_path) -> AtlassianMock:
    seed = Path(get_settings().atlassian_mock_dir)
    for name in ("confluence.json", "jira.json"):
        shutil.copy(seed / name, tmp_path)
    return AtlassianMock(tmp_path, "DEV")


@pytest.fixture()
def graph(jira):
    return build_graph(llm=FakeChatModel(), atlassian=jira)


def _created(jira: AtlassianMock) -> list[dict]:
    if not jira.created_file.exists():
        return []
    return json.loads(jira.created_file.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- router
@pytest.mark.parametrize(
    "query",
    [
        "Create a ticket: the login page crashes on Safari",
        "Tạo ticket sửa lỗi gửi email bị trùng",
        "Ước lượng effort cho việc thêm SSO",
        "Viết báo cáo tuần cho team dev",
    ],
)
def test_keyword_router_sends_actions_to_action_route(query):
    assert keyword_classify(query).route == "action"


def test_asking_about_a_ticket_is_rag_not_action():
    assert keyword_classify("What is the status of DEV-105?").route == "rag"
    assert route_label("action") == "[Routed via Action Agent]"


# --------------------------------------------------------------------------- graph
def test_ticket_waits_for_approval_then_is_created(graph, jira):
    first = run_query("Create a ticket: the login page crashes on Safari", "a1", graph=graph)
    assert first["route"] == "action" and first["label"] == "[Routed via Action Agent]"
    pending = first["pending_action"]
    assert pending["tool"] == "create_ticket" and pending["project"] == "DEV"
    assert (
        pending["summary"].startswith("The login page crashes") and pending["issue_type"] == "Bug"
    )
    assert _created(jira) == []  # nothing happens before the user confirms

    done = run_query("", "a1", graph=graph, resume={"approved": True})
    assert done["action"]["status"] == "done" and done["action"]["key"] == "DEV-107"
    assert "DEV-107" in done["response"] and done["pending_action"] is None
    assert [i["key"] for i in _created(jira)] == ["DEV-107"]


def test_cancelled_ticket_creates_nothing(graph, jira):
    run_query("Tạo ticket thêm dark mode cho dashboard", "a2", graph=graph)
    cancelled = run_query("", "a2", graph=graph, resume={"approved": False})
    assert cancelled["action"]["status"] == "cancelled"
    assert "huỷ" in cancelled["response"].lower()
    assert _created(jira) == []


def test_new_question_abandons_a_pending_ticket(graph, jira):
    run_query("Create a ticket: add CSV export", "a3", graph=graph)
    other = run_query("Hello", "a3", graph=graph)
    assert other["route"] == "general" and other["pending_action"] is None
    assert _created(jira) == []


def test_estimate_and_weekly_report_need_no_approval(graph):
    estimate = run_query("Estimate the effort to add Google SSO login", "a4", graph=graph)
    assert estimate["pending_action"] is None and estimate["action"]["tool"] == "estimate_effort"
    assert "story points" in estimate["response"]
    report = run_query("Write the weekly report for the DEV team", "a5", graph=graph)
    assert report["action"] == {"tool": "weekly_report", "status": "done", "issues": 6}
    assert "DEV-105" in report["response"] and "Blocked" in report["response"]


def test_jira_failure_is_reported_not_raised():
    class Broken(AtlassianMock):
        def create_issue(self, *args, **kwargs):
            raise AtlassianError("HTTP 401")

    graph = build_graph(llm=FakeChatModel(), atlassian=Broken(Path("/nonexistent"), "DEV"))
    run_query("Create a ticket: fix the build", "a6", graph=graph)
    failed = run_query("", "a6", graph=graph, resume={"approved": True})
    assert failed["action"]["status"] == "failed" and "HTTP 401" in failed["response"]


# --------------------------------------------------------------------------- AG-UI backend
def _body(text: str, thread: str, **props) -> dict:
    messages = [{"id": "m1", "role": "user", "content": text}] if text else []
    return {
        "threadId": thread,
        "runId": str(uuid.uuid4()),
        "messages": messages,
        "state": {},
        "tools": [],
        "context": [],
        "forwardedProps": props,
    }


def _events(client: TestClient, body: dict) -> list[dict]:
    response = client.post("/agent", json=body, headers={"accept": "text/event-stream"})
    assert response.status_code == 200
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]


@pytest.fixture()
def client(monkeypatch, graph):
    monkeypatch.setattr(server, "get_graph", lambda: graph)
    with TestClient(server.app) as test_client:
        yield test_client


def test_backend_pauses_and_resumes_on_the_same_thread(client, jira):
    thread = str(uuid.uuid4())
    events = _events(client, _body("Create a ticket: add audit log", thread, traceId="t-a"))
    tools = [e["toolCallName"] for e in events if e["type"] == "TOOL_CALL_START"]
    assert tools == ["router", "plan_action"]
    finished = events[-1]
    assert finished["type"] == "RUN_FINISHED"
    assert finished["result"]["pending_action"]["summary"] == "Add audit log"
    text = "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert "Confirm" in text

    resumed = _events(client, _body("", thread, traceId="t-a", resume={"approved": True}))
    assert [e["toolCallName"] for e in resumed if e["type"] == "TOOL_CALL_START"] == ["run_action"]
    result = resumed[-1]["result"]
    assert result["action"]["key"] == "DEV-107" and result["trace_id"] == "t-a"
    assert len(_created(jira)) == 1


def test_resume_without_pending_action_is_an_error(client):
    events = _events(client, _body("", str(uuid.uuid4()), resume={"approved": True}))
    assert events[-1]["type"] == "RUN_ERROR" and events[-1]["code"] == "NOTHING_TO_RESUME"


def test_admin_upload_and_sources(client, tmp_path):
    word = make_docx(tmp_path / "wifi.docx", ["Guest WiFi password rotates every Monday."])
    bad = tmp_path / "old.doc"
    bad.write_bytes(b"x")
    with word.open("rb") as w, bad.open("rb") as b:
        response = client.post(
            "/admin/upload",
            files=[("files", ("wifi.docx", w)), ("files", ("old.doc", b))],
            data={"access": "manager"},
        )
    report = {item["file"]: item for item in response.json()["files"]}
    assert report["wifi.docx"]["ok"] and report["wifi.docx"]["access"] == "manager"
    assert not report["old.doc"]["ok"]
    saved = get_settings().docs_dir / "manager" / "wifi.docx"
    assert saved.exists()
    sources = client.get("/admin/sources").json()
    assert sources["atlassian_mode"] == "mock"
    assert any(row["source"] == "docs/manager/wifi.docx" for row in sources["sources"])
    saved.unlink()
    assert client.post("/admin/upload", files=[], data={"access": "x"}).status_code in (400, 422)


def test_admin_sync(client):
    data = client.post("/admin/sync").json()
    assert data["mode"] == "mock" and data["jira"]["total"] > 0
