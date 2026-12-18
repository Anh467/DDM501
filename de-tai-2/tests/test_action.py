"""Action Agent (FR-17) with human approval (FR-18), over the graph and the AG-UI backend."""

from __future__ import annotations

import json
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app import server
from app.atlassian import AtlassianError, AtlassianMock, list_filter
from app.config import get_settings
from app.fake_llm import FakeChatModel
from app.graph import build_graph, route_label, run_query
from app.router import detect_language, keyword_classify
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
AUTH = {"Authorization": "Bearer test-token"}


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


def test_backend_pauses_and_resumes_on_the_same_thread(client, jira, monkeypatch):
    synced: list = []
    monkeypatch.setattr(server, "safe_sync", lambda sources=None: synced.append(sources))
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
    assert synced == [("jira",)]  # the new ticket is indexed right away


def test_two_confirmations_at_once_create_one_ticket(client, jira, monkeypatch):
    monkeypatch.setattr(server, "safe_sync", lambda sources=None: None)
    thread = str(uuid.uuid4())
    _events(client, _body("Create a ticket: add audit log", thread))
    confirm = _body("", thread, resume={"approved": True})
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(lambda body: _events(client, body), [confirm, confirm]))
    assert sorted(run[-1]["type"] for run in runs) == ["RUN_ERROR", "RUN_FINISHED"]
    assert len(_created(jira)) == 1


def test_resumed_turn_keeps_the_original_question_on_its_trace(client, monkeypatch):
    monkeypatch.setattr(server, "safe_sync", lambda sources=None: None)
    questions: list[str] = []
    monkeypatch.setattr(
        server, "finalize_trace", lambda props, result, query, **kw: questions.append(query)
    )
    thread, question = str(uuid.uuid4()), "Create a ticket: add audit log"
    _events(client, _body(question, thread))
    _events(client, _body("", thread, resume={"approved": True}))
    assert questions == [question, question]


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
            headers=AUTH,
        )
    report = {item["file"]: item for item in response.json()["files"]}
    assert report["wifi.docx"]["ok"] and report["wifi.docx"]["access"] == "manager"
    assert not report["old.doc"]["ok"]
    saved = get_settings().docs_dir / "manager" / "wifi.docx"
    assert saved.exists()
    sources = client.get("/admin/sources", headers=AUTH).json()
    assert sources["atlassian_mode"] == "mock"
    assert any(row["source"] == "docs/manager/wifi.docx" for row in sources["sources"])
    saved.unlink()
    empty = client.post("/admin/upload", files=[], data={"access": "x"}, headers=AUTH)
    assert empty.status_code in (400, 422)


def test_unreadable_upload_keeps_the_stored_file(client):
    def upload(data: bytes) -> dict:
        files = [("files", ("parking.txt", data))]
        response = client.post("/admin/upload", files=files, data={"access": "all"}, headers=AUTH)
        return response.json()["files"][0]

    original = b"Parking: every employee gets one free slot at building B."
    assert upload(original)["ok"]
    report = upload(b"   ")
    assert not report["ok"] and "parking.txt" in report["error"]
    saved = get_settings().docs_dir / "parking.txt"
    assert saved.read_bytes() == original
    saved.unlink()


def test_admin_sync(client):
    data = client.post("/admin/sync", headers=AUTH).json()
    assert data["mode"] == "mock" and data["jira"]["total"] > 0


# --------------------------------------------------------------------------- live Jira lookup
def _set_status(jira: AtlassianMock, key: str, status: str) -> None:
    path = jira.folder / "jira.json"
    issues = json.loads(path.read_text(encoding="utf-8"))
    for issue in issues:
        if issue["key"] == key:
            issue["status"] = status
    path.write_text(json.dumps(issues), encoding="utf-8")


def _stale_index(query, k, role):  # noqa: ARG001
    """Knowledge base snapshot taken before DEV-105 changed status."""
    from langchain_core.documents import Document

    return [
        Document(
            page_content="[DEV-105] Jira DEV-105\nType: Task. Status: Blocked.",
            metadata={"section_id": "DEV-105", "title": "Jira DEV-105", "access": "all"},
        )
    ]


def test_issue_keys_are_matched_case_insensitively_for_the_project_only():
    from app.graph import issue_keys

    query = "dev-105 vs DEV-105, NE-1, DEV-7, DEV-8, DEV-9"
    assert issue_keys(query, "DEV") == ["DEV-105", "DEV-7", "DEV-8"]
    assert issue_keys("no ticket here", "DEV") == []


def test_question_about_a_ticket_uses_its_live_status(jira):
    _set_status(jira, "DEV-105", "Shipped")
    graph = build_graph(llm=FakeChatModel(), retriever=_stale_index, atlassian=jira)
    out = run_query("What is the status of DEV-105?", str(uuid.uuid4()), graph=graph)
    assert "Shipped" in out["response"] and "Blocked" not in out["response"]
    assert out["sources"] == ["DEV-105"]


def test_live_lookup_failure_falls_back_to_the_index(jira):
    class _Down(AtlassianMock):
        def get_issues(self, keys):  # noqa: ARG002
            raise AtlassianError("HTTP 503")

    down = _Down(jira.folder, "DEV")
    graph = build_graph(llm=FakeChatModel(), retriever=_stale_index, atlassian=down)
    out = run_query("What is the status of DEV-105?", str(uuid.uuid4()), graph=graph)
    assert "Blocked" in out["response"]


def test_sync_can_refresh_jira_only():
    from app import database

    result = database.sync_atlassian(sources=("jira",))
    assert "jira" in result and "confluence" not in result


# --------------------------------------------------------------------------- existing tickets
def _issue(jira: AtlassianMock, key: str) -> dict | None:
    return next((i for i in jira.get_issues([key])), None)


def test_assign_the_ticket_just_created_updates_it_instead_of_creating_one(graph, jira):
    run_query("Create a ticket: the login page crashes on Safari", "u1", graph=graph)
    run_query("", "u1", graph=graph, resume={"approved": True})  # DEV-107

    pending = run_query("assign bug này cho chính tôi", "u1", graph=graph)["pending_action"]
    assert pending["tool"] == "update_ticket" and pending["key"] == "DEV-107"
    assert pending["changes"] == [
        {"label": "Assignee", "before": "Unassigned", "after": "DevMate Demo User"}
    ]
    assert _issue(jira, "DEV-107")["assignee"] == "Unassigned"  # nothing before approval

    done = run_query("", "u1", graph=graph, resume={"approved": True})
    assert done["action"] == {
        "tool": "update_ticket",
        "status": "done",
        "key": "DEV-107",
        "url": "mock://jira/browse/DEV-107",
    }
    assert _issue(jira, "DEV-107")["assignee"] == "DevMate Demo User"
    assert [i["key"] for i in _created(jira)] == ["DEV-107"]  # no second ticket


def test_move_status_priority_and_comment_in_one_update(graph, jira):
    query = "Chuyển DEV-101 sang Done, đổi priority High"
    pending = run_query(query, "u2", graph=graph)["pending_action"]
    labels = {c["label"]: c["after"] for c in pending["changes"]}
    assert labels == {"Status": "Done", "Priority": "High"}
    run_query("", "u2", graph=graph, resume={"approved": True})
    issue = _issue(jira, "DEV-101")
    assert issue["status"] == "Done" and issue["priority"] == "High"

    run_query("Thêm comment vào DEV-101: đã deploy lên staging", "u2b", graph=graph)
    run_query("", "u2b", graph=graph, resume={"approved": True})
    assert _issue(jira, "DEV-101")["comments"] == ["đã deploy lên staging"]


def test_cancelled_update_changes_nothing(graph, jira):
    run_query("Gán DEV-103 cho Le Hoa", "u3", graph=graph)
    out = run_query("", "u3", graph=graph, resume={"approved": False})
    assert out["action"]["status"] == "cancelled" and "không thay đổi" in out["response"]
    assert _issue(jira, "DEV-103")["assignee"] == "Unassigned"


def test_update_problems_are_answered_without_asking_for_approval(graph):
    unknown = run_query("Gán DEV-101 cho Nobody Xyz", "u4", graph=graph)
    assert unknown["pending_action"] is None and "Nobody Xyz" in unknown["response"]
    missing = run_query("Close DEV-999", "u5", graph=graph)
    assert missing["pending_action"] is None and "DEV-999" in missing["response"]
    no_key = run_query("assign bug này cho tôi", "u6", graph=graph)
    assert no_key["pending_action"] is None and "DEV-12" in no_key["response"]


def test_only_managers_can_delete_and_only_after_approval(graph, jira):
    employee = run_query("xoá ticket DEV-106", "d1", graph=graph, role="employee")
    assert employee["pending_action"] is None and "Quản lý" in employee["response"]
    assert _issue(jira, "DEV-106") is not None

    pending = run_query("xoá ticket DEV-106", "d2", graph=graph, role="manager")
    assert pending["pending_action"]["tool"] == "delete_ticket"
    assert "vĩnh viễn" in pending["response"]
    assert _issue(jira, "DEV-106") is not None
    done = run_query("", "d2", graph=graph, role="manager", resume={"approved": True})
    assert done["action"]["status"] == "done" and _issue(jira, "DEV-106") is None


def test_list_my_tickets_needs_no_approval(graph):
    run_query("Gán DEV-103 cho tôi", "l1", graph=graph)
    run_query("", "l1", graph=graph, resume={"approved": True})
    mine = run_query("my tickets", "l2", graph=graph)
    assert mine["pending_action"] is None and mine["action"]["tool"] == "list_tickets"
    assert "DEV-103" in mine["response"] and "DEV-101" not in mine["response"]


def test_open_bugs_include_the_ones_in_progress_and_in_review(graph):
    """The planner answers "Open"; that was read as "To Do" and hid every bug someone works on."""
    bugs = run_query("Liệt kê các bug đang mở", "l3", graph=graph)
    assert bugs["action"]["tool"] == "list_tickets"
    assert "DEV-101" in bugs["response"] and "DEV-104" in bugs["response"]
    assert "DEV-102" not in bugs["response"]  # a task that is done


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("Open", "open"),
        ("đang mở", "open"),
        ("chưa xong", "open"),
        ("Not Done", "open"),
        ("To Do", "new"),
        ("Reopened", "new"),
        ("In Review", "indeterminate"),
        ("Done", "done"),
    ],
)
def test_status_filter_of_a_ticket_list(status, expected):
    assert list_filter(status) == expected


@pytest.mark.parametrize(
    ("query", "language"),
    [
        ("Create a ticket: fix the login page", "English"),
        ("Tạo ticket sửa lỗi login", "Vietnamese"),
    ],
)
def test_ticket_texts_are_written_in_the_language_of_the_request(jira, query, language):
    prompts: list[str] = []

    class Recording(FakeChatModel):
        def with_structured_output(self, schema, **kwargs):
            answer = super().with_structured_output(schema, **kwargs)
            if "tool" not in schema.model_fields:
                return answer
            return RunnableLambda(lambda m: prompts.append(str(m[0].content)) or answer.invoke(m))

    run_query(query, "w1", graph=build_graph(llm=Recording(), atlassian=jira))
    assert f"Write summary, description and rationale in {language}" in prompts[0]


def test_estimate_names_the_work_when_the_plan_has_no_title(jira):
    class NoTitle(FakeChatModel):
        def with_structured_output(self, schema, **kwargs):
            plan = super().with_structured_output(schema, **kwargs)
            if "tool" not in schema.model_fields:
                return plan
            return plan | (lambda p: p.model_copy(update={"summary": ""}))

    graph = build_graph(llm=NoTitle(), atlassian=jira)
    answer = run_query("Ước lượng effort cho việc thêm SSO", "e1", graph=graph)["response"]
    assert "SSO" in answer.splitlines()[0] and "“”" not in answer


@pytest.mark.llm
def test_llm_lists_every_open_bug_and_names_the_estimated_work(real_llm, jira):
    graph = build_graph(llm=real_llm, atlassian=jira)
    bugs = run_query("Liệt kê các bug đang mở", "o1", graph=graph)["response"]
    assert "DEV-101" in bugs and "DEV-104" in bugs
    estimate = run_query("Ước lượng effort cho việc thêm xuất báo cáo PDF", "o2", graph=graph)
    title, reason = estimate["response"].split("”")[0], estimate["response"].split("points).")[-1]
    assert "PDF" in title and detect_language(reason) == "vi", estimate["response"]


@pytest.mark.parametrize(
    "query",
    [
        "assign bug này cho chính tôi",
        "Gán DEV-12 cho An",
        "xoá DEV-12",
        "Close DEV-5",
        "Liệt kê các bug đang mở của tôi",
        "đổi trạng thái DEV-3 sang Done",
    ],
)
def test_keyword_router_sends_ticket_changes_to_action(query):
    assert keyword_classify(query).route == "action"


def test_status_that_needs_an_assignee_is_applied_after_assigning(jira):
    class _AssigneeOnlyStart(AtlassianMock):
        """Like Jira's classic workflow: only the assignee may start progress."""

        def transitions(self, key):
            options = super().transitions(key)
            issue = self.get_issues([key])[0]
            if issue.get("assignee") in ("", "Unassigned"):
                options = [o for o in options if o["to"] != "In Progress"]
            return options

    client = _AssigneeOnlyStart(jira.folder, "DEV")
    graph = build_graph(llm=FakeChatModel(), atlassian=client)
    alone = run_query("Chuyển DEV-103 sang In Progress", "s1", graph=graph)
    assert alone["pending_action"] is None and "gán DEV-103 cho tôi" in alone["response"]

    pending = run_query("Gán DEV-103 cho tôi và chuyển sang In Progress", "s2", graph=graph)
    assert {c["label"] for c in pending["pending_action"]["changes"]} == {"Assignee", "Status"}
    run_query("", "s2", graph=graph, resume={"approved": True})
    issue = client.get_issues(["DEV-103"])[0]
    assert issue["assignee"] == "DevMate Demo User" and issue["status"] == "In Progress"


def test_unknown_or_ambiguous_person_is_not_guessed(graph):
    out = run_query("Gán DEV-101 cho Tran Khong Co", "p1", graph=graph)
    assert out["pending_action"] is None and "Tran Khong Co" in out["response"]


def test_delete_is_refused_before_approval_when_jira_forbids_it(jira):
    class _NoDelete(AtlassianMock):
        def can_delete(self, key):  # noqa: ARG002
            return False

    graph = build_graph(llm=FakeChatModel(), atlassian=_NoDelete(jira.folder, "DEV"))
    out = run_query("xoá ticket DEV-106", "nd1", graph=graph, role="admin")
    assert out["pending_action"] is None and "Delete issues" in out["response"]


# --------------------------------------------------------------------------- follow-ups
def test_follow_up_question_is_resolved_from_the_conversation():
    seen: list[str] = []

    def retriever(query, k, role):  # noqa: ARG001
        seen.append(query)
        return []

    graph = build_graph(llm=FakeChatModel(), retriever=retriever)
    run_query("What are our code review rules?", "f1", graph=graph)
    first_turn = len(seen)
    run_query("ý tôi là quy trình đó", "f1", graph=graph)
    follow_up = seen[first_turn:]
    assert follow_up and all("code review" in q for q in follow_up)  # incl. rewrites


def test_first_question_is_not_rewritten():
    seen: list[str] = []
    graph = build_graph(
        llm=FakeChatModel(),
        retriever=lambda q, k, role: seen.append(q) or [],  # noqa: ARG005
    )
    run_query("What are our code review rules?", "f2", graph=graph)
    assert seen[0] == "What are our code review rules?"


def test_made_up_citations_are_removed_and_results_merged():
    from app.graph import _drop_unknown_citations, _merge_docs

    text = "Allowance is **500k** [CONF-1]. Per diem [SEC-01]."
    assert _drop_unknown_citations(text, {"CONF-1"}) == "Allowance is **500k** [CONF-1]. Per diem."
    a = [{"content": "a1"}, {"content": "a2"}, {"content": "x"}]
    b = [{"content": "x"}, {"content": "b2"}]
    assert [d["content"] for d in _merge_docs(a, b)] == ["a1", "x", "a2", "b2"]


def test_vietnamese_question_also_searches_in_english():
    seen: list[str] = []
    graph = build_graph(
        llm=FakeChatModel(),
        retriever=lambda q, k, role: seen.append(q) or [],  # noqa: ARG005
    )
    run_query("Chính sách khách sạn khi đi công tác là gì?", "vi1", graph=graph)
    assert seen[0].startswith("Chính sách khách sạn") and "hotel" in seen[1]
