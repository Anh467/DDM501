"""Jira / Confluence client, JSON simulator, PDF / Word loaders and source sync."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest

from app import database
from app.atlassian import (
    AtlassianCloud,
    AtlassianError,
    AtlassianMock,
    adf_to_text,
    clean_labels,
    html_to_text,
    text_to_adf,
)
from app.config import get_settings
from app.loaders import (
    UnsupportedDocumentError,
    document_id,
    read_document,
    safe_filename,
)

BASE = "https://tekora.atlassian.net"


# --------------------------------------------------------------------------- helpers
def make_pdf(path: Path, text: str) -> Path:
    """Write a one-page PDF with a text layer (no external library needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    path.write_bytes(bytes(out))
    return path


def make_docx(path: Path, paragraphs: list[str], table: list[list[str]] | None = None) -> Path:
    """Write a Word document with python-docx."""
    import docx

    document = docx.Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table:
        grid = document.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                grid.cell(r, c).text = value
    document.save(str(path))
    return path


def cloud(handler) -> AtlassianCloud:
    return AtlassianCloud(BASE, "bot@tekora.dev", "token", "DEV", httpx.MockTransport(handler))


# --------------------------------------------------------------------------- text helpers
def test_html_to_text_keeps_blocks_and_tables():
    markup = (
        "<h2>Rollback</h2><p>Run <code>make rollback</code>.</p><ul><li>One</li><li>Two</li></ul>"
        "<table><tr><th>Env</th><th>Port</th></tr><tr><td>API</td><td>8000</td></tr></table>"
    )
    text = html_to_text(markup)
    assert text.splitlines()[:4] == ["Rollback", "Run make rollback.", "One", "Two"]
    assert "API | 8000" in text


def test_adf_round_trip_and_labels():
    adf = text_to_adf("First line\n\nSecond line")
    assert adf["type"] == "doc" and len(adf["content"]) == 2
    assert adf_to_text(adf).split() == ["First", "line", "Second", "line"]
    assert clean_labels(["dev mate", "ok", " "]) == ["dev-mate", "ok"]


# --------------------------------------------------------------------------- real client
def test_cloud_confluence_pages_follow_pagination():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert request.headers["authorization"].startswith("Basic ")
        if request.url.path == "/wiki/api/v2/spaces":
            assert request.url.params["keys"] == "ENG"
            return httpx.Response(200, json={"results": [{"id": "77", "key": "ENG"}]})
        page = {
            "id": "1" if "cursor" not in str(request.url) else "2",
            "title": "Runbook",
            "body": {"storage": {"value": "<p>Deploy on Tuesday.</p>"}},
            "_links": {"webui": "/spaces/ENG/pages/1"},
            "version": {"createdAt": "2026-12-01T00:00:00Z"},
        }
        links = (
            {}
            if "cursor" in str(request.url)
            else {"next": "/wiki/api/v2/spaces/77/pages?cursor=abc"}
        )
        return httpx.Response(200, json={"results": [page], "_links": links})

    pages = cloud(handler).confluence_pages(("ENG",))
    assert [p["id"] for p in pages] == ["1", "2"]
    assert pages[0]["text"] == "Deploy on Tuesday."
    assert pages[0]["url"] == f"{BASE}/wiki/spaces/ENG/pages/1"
    assert len(calls) == 3


def test_cloud_jira_search_uses_enhanced_jql_endpoint():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/rest/api/3/search/jql"
        body = json.loads(request.content)
        assert body["jql"] == "project = DEV" and "summary" in body["fields"]
        issue = {
            "key": "DEV-1",
            "fields": {
                "summary": "Fix login",
                "status": {"name": "Done"},
                "assignee": None,
                "priority": {"name": "High"},
                "issuetype": {"name": "Bug"},
                "description": text_to_adf("Steps to reproduce"),
                "labels": ["auth"],
                "updated": "2026-12-01T00:00:00.000+0000",
            },
        }
        return httpx.Response(200, json={"issues": [issue], "isLast": True})

    issues = cloud(handler).jira_issues("project = DEV", 50)
    assert issues[0]["key"] == "DEV-1" and issues[0]["assignee"] == "Unassigned"
    assert issues[0]["description"] == "Steps to reproduce"
    assert issues[0]["url"] == f"{BASE}/browse/DEV-1"


def test_cloud_create_issue_sends_adf_and_returns_key():
    def handler(request: httpx.Request) -> httpx.Response:
        fields = json.loads(request.content)["fields"]
        assert fields["project"] == {"key": "DEV"} and fields["issuetype"] == {"name": "Task"}
        assert fields["description"]["type"] == "doc" and fields["labels"] == ["devmate"]
        return httpx.Response(201, json={"id": "10001", "key": "DEV-42"})

    created = cloud(handler).create_issue("Add SSO", "Context", "Task", ["devmate"])
    assert created == {"key": "DEV-42", "url": f"{BASE}/browse/DEV-42"}


def test_cloud_auth_error_is_readable():
    client = cloud(lambda request: httpx.Response(401, json={}))
    with pytest.raises(AtlassianError, match="ATLASSIAN_API_TOKEN"):
        client.jira_issues("project = DEV", 10)


# --------------------------------------------------------------------------- simulator
def test_mock_creates_tickets_in_a_file(tmp_path):
    seed = Path(get_settings().atlassian_mock_dir)
    for name in ("confluence.json", "jira.json"):
        shutil.copy(seed / name, tmp_path)
    mock = AtlassianMock(tmp_path, "DEV")
    first = mock.create_issue("A", "desc", "Task", ["devmate"])
    second = mock.create_issue("B", "desc", "Bug", [])
    assert first["key"] == "DEV-107" and second["key"] == "DEV-108"
    saved = json.loads((tmp_path / "jira_created.json").read_text(encoding="utf-8"))
    assert [i["key"] for i in saved] == ["DEV-107", "DEV-108"]
    assert {"DEV-107", "DEV-101"} <= {i["key"] for i in mock.jira_issues("", 100)}
    assert {p["space"] for p in mock.confluence_pages(("HR",))} == {"HR"}


# --------------------------------------------------------------------------- loaders
def test_read_pdf_docx_and_text(tmp_path):
    pdf = make_pdf(tmp_path / "guide.pdf", "Parking costs 5 dollars per day")
    assert "Parking costs 5 dollars per day" in read_document(pdf)
    word = make_docx(
        tmp_path / "faq.docx", ["Lunch is served at noon."], [["Floor", "Team"], ["3", "QA"]]
    )
    text = read_document(word)
    assert "Lunch is served at noon." in text and "3 | QA" in text
    note = tmp_path / "note.md"
    note.write_text("# Title\n\n\n\nBody", encoding="utf-8")
    assert read_document(note) == "# Title\n\nBody"


def test_unsupported_and_empty_documents_are_rejected(tmp_path):
    old = tmp_path / "legacy.doc"
    old.write_bytes(b"binary")
    with pytest.raises(UnsupportedDocumentError, match=".docx"):
        read_document(old)
    empty = tmp_path / "empty.txt"
    empty.write_text("   ", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentError):
        read_document(empty)


def test_document_ids_and_file_names_are_safe():
    assert document_id("a.pdf") == document_id("A.PDF")
    assert document_id("a.pdf").startswith("DOC-") and len(document_id("a.pdf")) == 9
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("Báo cáo <Q4>.PDF") == "Báo cáo _Q4.pdf"


# --------------------------------------------------------------------------- knowledge base
def test_sync_source_only_touches_its_own_chunks():
    handbook = database.get_vectorstore().get(where={"source": "company_policies.txt"})["ids"]
    section = database.Document(
        page_content="Temporary text about quarterly planning.",
        metadata={"section_id": "TMP-1", "title": "Temp", "access": "all"},
    )
    assert database.sync_source("unit-test", [section])["added"] == 1
    assert database.sync_source("unit-test", [section])["added"] == 0
    assert database.sync_source("unit-test", [])["deleted"] == 1
    after = database.get_vectorstore().get(where={"source": "company_policies.txt"})["ids"]
    assert sorted(after) == sorted(handbook)


def test_uploaded_documents_are_indexed_with_access(tmp_path):
    docs = get_settings().docs_dir
    (docs / "manager").mkdir(parents=True, exist_ok=True)
    public = make_docx(docs / "parking.docx", ["Visitor parking is on level B2 near gate 4."])
    secret = make_pdf(docs / "manager" / "raises.pdf", "Raise pool for 2027 is 6 percent")
    try:
        counts = database.ingest_docs_dir()
        assert counts["total"] >= 2
        hit = database.retrieve("visitor parking level gate", k=2, role="employee")
        assert hit[0].metadata["title"] == "parking.docx"
        assert hit[0].metadata["section_id"] == document_id("parking.docx")
        employee = database.retrieve("raise pool 2027 percent", k=10, role="employee")
        assert "raises.pdf" not in {d.metadata["title"] for d in employee}
        manager = database.retrieve("raise pool 2027 percent", k=2, role="manager")
        assert manager[0].metadata["title"] == "raises.pdf"
    finally:
        public.unlink()
        secret.unlink()
    removed = database.ingest_docs_dir()
    assert removed["deleted"] >= 2
    sources = {row["source"] for row in database.list_sources()}
    assert not any(s.startswith("docs/") for s in sources)


def test_sync_atlassian_indexes_confluence_and_jira_with_access():
    result = database.sync_atlassian()
    assert result["mode"] == "mock"
    assert result["confluence"]["total"] > 0 and result["jira"]["total"] > 0
    jira = database.retrieve("Postgres upgrade blocked RDS maintenance", k=2)
    assert jira[0].metadata["section_id"] == "DEV-105"
    deploy = database.retrieve("production deployment Tuesday Thursday release", k=2)
    assert deploy[0].metadata["section_id"] == "CONF-101"
    employee = database.retrieve("2027 engineering budget headcount", k=10, role="employee")
    assert "CONF-301" not in {d.metadata["section_id"] for d in employee}
    manager = database.retrieve("2027 engineering budget headcount", k=3, role="manager")
    assert "CONF-301" in {d.metadata["section_id"] for d in manager}
    assert database.sync_atlassian()["jira"]["added"] == 0  # idempotent


class _NoConfluence(AtlassianMock):
    """Mock whose token reaches Jira but is refused by Confluence (HTTP 401)."""

    def confluence_pages(self, spaces: tuple[str, ...]) -> list[dict]:  # noqa: ARG002
        """Refuse like a token without Confluence access."""
        raise AtlassianError("HTTP 401")


def test_sync_atlassian_keeps_jira_when_confluence_fails():
    settings = get_settings()
    database.sync_atlassian()  # seed both sources
    client = _NoConfluence(Path(settings.atlassian_mock_dir), settings.jira_project_key)
    result = database.sync_atlassian(client=client)
    assert result["confluence"] == {"error": "HTTP 401"}
    assert result["jira"]["total"] > 0
    kept = {row["source"] for row in database.list_sources()}
    assert {"confluence", "jira"} <= kept  # failed source keeps its old chunks


def test_sync_atlassian_raises_when_both_sources_fail():
    class _Down(_NoConfluence):
        """Mock that refuses both products."""

        def jira_issues(self, jql: str, limit: int) -> list[dict]:  # noqa: ARG002
            """Refuse Jira too."""
            raise AtlassianError("HTTP 401")

    settings = get_settings()
    with pytest.raises(AtlassianError, match="Confluence: .*Jira: "):
        database.sync_atlassian(client=_Down(Path(settings.atlassian_mock_dir), "DEV"))


def test_cloud_issue_status_falls_back_to_category_when_garbled():
    from app.atlassian import _issue

    raw = {
        "key": "DEMO-4",
        "fields": {
            "summary": "Migrate CI",
            "status": {"name": "Đ� xong", "statusCategory": {"key": "done"}},
        },
    }
    assert _issue(raw, "https://x.atlassian.net")["status"] == "Done"
    raw["fields"]["status"] = {"name": "Thực hiện", "statusCategory": {"key": "new"}}
    assert _issue(raw, "https://x.atlassian.net")["status"] == "Thực hiện"


def test_cloud_update_delete_and_search_send_the_right_requests():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, body, dict(request.url.params)))
        if request.url.path.endswith("/search/jql"):
            return httpx.Response(200, json={"issues": [], "isLast": True})
        if request.url.path.endswith("/myself"):
            return httpx.Response(200, json={"accountId": "acc-1", "displayName": "Bao"})
        return httpx.Response(204)

    client = cloud(handler)
    assert client.find_user("me") == {"account_id": "acc-1", "name": "Bao"}
    client.update_issue(
        "DEV-1", assignee_id="acc-1", priority="High", transition_id="31", comment="done"
    )
    client.update_issue("DEV-2", assignee_id="")
    client.delete_issue("DEV-3")
    client.search_issues(assignee_id='acc"1', status_category="indeterminate", issue_type="Bug")
    put = calls[1]
    assert put[:2] == ("PUT", "/rest/api/3/issue/DEV-1")
    assert put[2] == {"fields": {"assignee": {"accountId": "acc-1"}, "priority": {"name": "High"}}}
    assert calls[2][:3] == (
        "POST",
        "/rest/api/3/issue/DEV-1/transitions",
        {"transition": {"id": "31"}},
    )
    assert calls[3][1] == "/rest/api/3/issue/DEV-1/comment"
    assert calls[4][2] == {"fields": {"assignee": None}}  # unassign
    assert calls[5][:2] == ("DELETE", "/rest/api/3/issue/DEV-3")
    jql = calls[6][2]["jql"]
    assert 'assignee = "acc\\"1"' in jql and 'statusCategory = "In Progress"' in jql
    assert jql.startswith("project = DEV AND") and 'issuetype = "Bug"' in jql
    client.search_issues(status_category="open")
    assert "statusCategory != Done" in calls[7][2]["jql"]


def test_pick_transition_understands_vietnamese_synonyms():
    from app.atlassian import pick_transition

    options = [
        {"id": "11", "name": "Start", "to": "In Progress", "category": "indeterminate"},
        {"id": "31", "name": "Resolve", "to": "Resolved", "category": "done"},
    ]
    assert pick_transition(options, "xong")["id"] == "31"
    assert pick_transition(options, "Done")["id"] == "31"
    assert pick_transition(options, "đang làm")["id"] == "11"
    assert pick_transition(options, "resolved")["id"] == "31"
    assert pick_transition(options, "Blocked") is None


def test_match_person_needs_every_word_and_reports_ambiguity():
    from app.atlassian import match_person

    people = [
        {"account_id": "1", "name": "Nguyen Nhat Anh"},
        {"account_id": "2", "name": "Lê Hoà"},
        {"account_id": "3", "name": "Le Minh"},
    ]
    assert match_person("Nguyen Van Khong Ton Tai", people) is None  # no partial match
    assert match_person("le hoa", people)["account_id"] == "2"  # accents ignored
    assert match_person("Le", people) == {"candidates": ["Le Minh", "Lê Hoà"]}
    assert match_person("Anh", people)["account_id"] == "1"


def test_cloud_403_shows_jiras_own_message():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"errorMessages": ["You do not have permission to delete"]})

    with pytest.raises(AtlassianError, match="permission to delete"):
        cloud(handler).delete_issue("DEV-1")
