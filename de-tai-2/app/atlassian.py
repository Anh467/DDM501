"""Jira and Confluence: Atlassian Cloud REST client and an offline JSON simulator.

Owner: Bảo. Used by the knowledge base (Confluence pages and Jira issues are synced into Chroma)
and by the Action Agent (create tickets, weekly report).

* :class:`AtlassianCloud` talks to a real site (``ATLASSIAN_URL`` + e-mail + API token):
  Confluence REST v2 for pages, Jira REST v3 (``/search/jql``, ``/issue``) for issues.
* :class:`AtlassianMock` reads seed data from ``data/mock_atlassian/*.json`` and writes created
  tickets to ``jira_created.json`` (FR-17). It is used when no token is configured, so the
  whole app and the tests run offline.
* Both return the same plain dicts, so callers never know which one they use.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

import httpx

from app.config import get_settings

CONFLUENCE_PREFIX = "CONF"
_BLOCK_TAGS = frozenset(
    "p div br li tr h1 h2 h3 h4 h5 h6 pre blockquote table ul ol section".split()
)
_LABEL_RE = re.compile(r"[^A-Za-z0-9_-]+")


class AtlassianError(RuntimeError):
    """A Jira/Confluence call failed; the message is safe to show to the user."""


# --------------------------------------------------------------------------- text helpers
class _TextExtractor(HTMLParser):
    """Collect the text of Confluence storage-format XHTML, one line per block element."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_to_text(markup: str) -> str:
    """Convert Confluence storage XHTML to plain text.

    Args:
        markup: Page body in storage format.

    Returns:
        Text with one line per paragraph, list item or table row.
    """
    parser = _TextExtractor()
    parser.feed(markup or "")
    lines = (re.sub(r"[ \t]+", " ", line).strip(" |") for line in "".join(parser.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def adf_to_text(node: Any) -> str:
    """Convert an Atlassian Document Format tree (Jira descriptions) to plain text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(adf_to_text(child) for child in node)
    kind = node.get("type")
    if kind == "text":
        return node.get("text", "")
    if kind == "hardBreak":
        return "\n"
    inner = adf_to_text(node.get("content", []))
    if kind == "listItem":
        return f"- {inner.strip()}\n"
    if kind in ("paragraph", "heading", "codeBlock", "blockquote", "rule"):
        return f"{inner.strip()}\n"
    return inner


def text_to_adf(text: str) -> dict[str, Any]:
    """Build an ADF document with one paragraph per non-empty line."""
    paragraphs = [
        {"type": "paragraph", "content": [{"type": "text", "text": line}]}
        for line in text.splitlines()
        if line.strip()
    ]
    return {"type": "doc", "version": 1, "content": paragraphs}


def clean_labels(labels: list[str] | None) -> list[str]:
    """Jira labels cannot contain spaces: replace invalid characters with ``-``."""
    return [_LABEL_RE.sub("-", label).strip("-") for label in labels or [] if label.strip()]


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.000+0000")


# --------------------------------------------------------------------------- interface
class Atlassian(Protocol):
    """What the rest of DevMate needs from Jira and Confluence."""

    mode: str

    def confluence_pages(self, spaces: tuple[str, ...]) -> list[dict[str, Any]]:
        """Return the current pages of the given spaces."""

    def jira_issues(self, jql: str, limit: int) -> list[dict[str, Any]]:
        """Return issues matching ``jql``."""

    def recent_issues(self, days: int) -> list[dict[str, Any]]:
        """Return issues of the project updated in the last ``days`` days."""

    def get_issues(self, keys: list[str]) -> list[dict[str, Any]]:
        """Return the current state of the given issues; unknown keys are skipped."""

    def search_issues(
        self,
        assignee_id: str = "",
        status_category: str = "",
        issue_type: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Issues of the project filtered by assignee account, status and type.

        ``status_category`` is a Jira status category, or ``open`` for everything not done.
        """

    def find_user(self, query: str) -> dict[str, Any] | None:
        """Resolve ``me`` or a name to ``{"account_id", "name"}`` (or ``{"candidates"}``)."""

    def transitions(self, key: str) -> list[dict[str, str]]:
        """Workflow transitions available now: ``id``, ``name``, ``to``, ``category``."""

    def update_issue(
        self,
        key: str,
        assignee_id: str | None = None,
        priority: str | None = None,
        transition_id: str | None = None,
        comment: str | None = None,
    ) -> None:
        """Assign (``""`` unassigns), change priority, move status and/or add a comment."""

    def can_delete(self, key: str) -> bool:
        """Whether DevMate's Jira account may delete ``key``."""

    def delete_issue(self, key: str) -> None:
        """Delete the issue permanently."""

    def create_issue(
        self, summary: str, description: str, issue_type: str, labels: list[str]
    ) -> dict[str, Any]:
        """Create an issue and return ``key`` and ``url``."""


_STATUS_CATEGORY_NAMES = {"new": "To Do", "indeterminate": "In Progress", "done": "Done"}


def _status_name(status: dict[str, Any]) -> str:
    """Status name, or its category's standard name when Jira returns a garbled one.

    Some localised sites (e.g. Vietnamese) return default status names with U+FFFD
    replacement characters, such as ``"Đ\ufffd xong"``.
    """
    name = str(status.get("name", ""))
    if "\ufffd" not in name:
        return name
    category = (status.get("statusCategory") or {}).get("key", "")
    return _STATUS_CATEGORY_NAMES.get(category, name.replace("\ufffd", "?"))


def _issue(raw: dict[str, Any], base_url: str) -> dict[str, Any]:
    """Normalise a Jira REST v3 issue to DevMate's plain dict."""
    fields = raw.get("fields") or {}
    description = fields.get("description")
    return {
        "key": raw.get("key", ""),
        "summary": fields.get("summary") or "",
        "status": _status_name(fields.get("status") or {}),
        "assignee": (fields.get("assignee") or {}).get("displayName", "Unassigned"),
        "priority": (fields.get("priority") or {}).get("name", ""),
        "issue_type": (fields.get("issuetype") or {}).get("name", ""),
        "description": adf_to_text(description).strip()
        if isinstance(description, dict)
        else str(description or ""),
        "labels": fields.get("labels") or [],
        "updated": fields.get("updated") or "",
        "url": f"{base_url}/browse/{raw.get('key', '')}",
    }


STATUS_CATEGORIES = ("new", "indeterminate", "done")


def status_category(name: str) -> str:
    """Map a status name typed by a user (English or Vietnamese) to a Jira status category.

    Returns ``new`` / ``indeterminate`` / ``done``, or ``""`` when the name is not a known
    synonym (it is then matched against the transition names as typed).
    """
    plain = _plain(name)
    if any(
        w in plain for w in ("done", "resolv", "close", "xong", "hoan thanh", "dong", "complete")
    ):
        return "done"
    if any(
        w in plain for w in ("progress", "doing", "dang lam", "dang xu ly", "review", "started")
    ):
        return "indeterminate"
    if any(w in plain for w in ("to do", "todo", "open", "reopen", "backlog", "mo lai", "can lam")):
        return "new"
    return ""


OPEN = "open"
_OPEN_WORDS = ("open", "dang mo", "not done", "chua xong", "chua hoan thanh", "unresolved")


def list_filter(name: str) -> str:
    """Status filter of a ticket list: ``open`` (everything not done) or a status category.

    "Open" means something else here than in :func:`status_category`, where it is the target of
    a move ("reopen it") and therefore only ``new``.
    """
    plain = _plain(name)
    if "reopen" not in plain and any(w in plain for w in _OPEN_WORDS):
        return OPEN
    return status_category(name)


def _plain(text: str) -> str:
    """Lower-case and accent-free (đ -> d) text for keyword matching."""
    import unicodedata

    normalized = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def match_person(query: str, people: list[dict[str, str]]) -> dict[str, Any] | None:
    """The one person whose name contains every word of ``query`` (accents ignored).

    Returns the person, ``{"candidates": [names]}`` when several match and none exactly, or
    None when nobody matches.
    """
    words = _plain(query).split()
    if not words:
        return None
    hits = [p for p in people if all(w in _plain(p["name"]).split() for w in words)]
    exact = [p for p in hits if _plain(p["name"]) == " ".join(words)]
    if len(exact) == 1 or len(hits) == 1:
        return (exact or hits)[0]
    if hits:
        return {"candidates": sorted({p["name"] for p in hits})}
    return None


def pick_transition(transitions: list[dict[str, str]], wanted: str) -> dict[str, str] | None:
    """Choose the transition that reaches ``wanted`` (status name or a synonym such as "xong")."""
    target = _plain(wanted).strip()
    for item in transitions:
        if target in (_plain(item["to"]), _plain(item["name"])):
            return item
    category = status_category(wanted)
    candidates = [t for t in transitions if category and t.get("category") == category]
    # a synonym ("xong" -> Resolved) is only safe when its category leaves one choice;
    # "Done" may map to Resolved or Closed, both finish the ticket
    if len(candidates) == 1 or (category == "done" and candidates):
        return candidates[0]
    return None


class AtlassianCloud:
    """Client of a real Atlassian Cloud site (basic auth with e-mail + API token)."""

    mode = "cloud"
    ISSUE_FIELDS = (
        "summary",
        "status",
        "assignee",
        "priority",
        "issuetype",
        "description",
        "labels",
        "updated",
    )

    def __init__(
        self,
        base_url: str,
        email: str,
        token: str,
        project_key: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Create the client.

        Args:
            base_url: Site URL such as ``https://tekora.atlassian.net``.
            email: Atlassian account e-mail.
            token: API token of that account.
            project_key: Jira project used for created tickets and the weekly report.
            transport: Optional httpx transport (tests).
        """
        self.base_url = base_url.rstrip("/")
        self.project_key = project_key
        self.http = httpx.Client(
            base_url=self.base_url,
            auth=(email, token),
            headers={"Accept": "application/json"},
            timeout=httpx.Timeout(20.0, connect=5.0),
            transport=transport,
        )

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise AtlassianError(f"Không kết nối được Atlassian ({type(exc).__name__}).") from exc
        if response.status_code in (401, 403):
            detail = _jira_errors(response)
            raise AtlassianError(
                f"Atlassian từ chối truy cập (HTTP {response.status_code})"
                + (f": {detail}" if detail else "")
                + ". Kiểm tra ATLASSIAN_EMAIL / ATLASSIAN_API_TOKEN và quyền trên project/space."
            )
        if response.status_code >= 400:
            detail = response.text[:300]
            raise AtlassianError(f"Atlassian lỗi HTTP {response.status_code}: {detail}")
        return response.json() if response.content else {}

    def confluence_pages(self, spaces: tuple[str, ...]) -> list[dict[str, Any]]:
        """Return every current page of ``spaces`` with its body as plain text."""
        if not spaces:
            return []
        found = self._call("GET", "/wiki/api/v2/spaces", params={"keys": ",".join(spaces)})
        pages: list[dict[str, Any]] = []
        for space in found.get("results", []):
            path: str | None = f"/wiki/api/v2/spaces/{space['id']}/pages"
            params: dict[str, Any] | None = {"body-format": "storage", "limit": 100}
            while path:
                body = self._call("GET", path, params=params)
                for page in body.get("results", []):
                    storage = ((page.get("body") or {}).get("storage") or {}).get("value", "")
                    webui = (page.get("_links") or {}).get("webui", "")
                    pages.append(
                        {
                            "id": str(page["id"]),
                            "space": space.get("key", ""),
                            "title": page.get("title", ""),
                            "text": html_to_text(storage),
                            "url": f"{self.base_url}/wiki{webui}" if webui else "",
                            "updated": (page.get("version") or {}).get("createdAt", ""),
                        }
                    )
                path, params = (body.get("_links") or {}).get("next"), None
        return pages

    def jira_issues(self, jql: str, limit: int) -> list[dict[str, Any]]:
        """Search issues with the enhanced JQL search API (``/rest/api/3/search/jql``)."""
        issues: list[dict[str, Any]] = []
        token: str | None = None
        while len(issues) < limit:
            payload: dict[str, Any] = {
                "jql": jql,
                "maxResults": min(100, limit - len(issues)),
                "fields": list(self.ISSUE_FIELDS),
            }
            if token:
                payload["nextPageToken"] = token
            body = self._call("POST", "/rest/api/3/search/jql", json=payload)
            issues += [_issue(raw, self.base_url) for raw in body.get("issues", [])]
            token = body.get("nextPageToken")
            if body.get("isLast", True) or not token:
                break
        return issues[:limit]

    def get_issues(self, keys: list[str]) -> list[dict[str, Any]]:
        """Fetch issues one by one (live lookup); a missing or forbidden key is skipped."""
        issues = []
        for key in keys:
            response = self.http.get(
                f"/rest/api/3/issue/{key}", params={"fields": ",".join(self.ISSUE_FIELDS)}
            )
            if response.status_code in (401, 403):
                self._call("GET", f"/rest/api/3/issue/{key}")  # raises the auth error message
            if response.status_code == 404:
                continue
            if response.status_code >= 400:
                raise AtlassianError(f"Atlassian lỗi HTTP {response.status_code}: {key}")
            issues.append(_issue(response.json(), self.base_url))
        return issues

    def search_issues(
        self,
        assignee_id: str = "",
        status_category: str = "",
        issue_type: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Issues of the project; filters are built here, never taken from the model as JQL."""
        clauses = [f"project = {self.project_key}"]
        if assignee_id == "unassigned":
            clauses.append("assignee IS EMPTY")
        elif assignee_id:
            clauses.append(f'assignee = "{_jql_value(assignee_id)}"')
        if status_category == OPEN:
            clauses.append("statusCategory != Done")
        elif status_category in STATUS_CATEGORIES:
            name = {"new": "To Do", "indeterminate": "In Progress", "done": "Done"}
            clauses.append(f'statusCategory = "{name[status_category]}"')
        if issue_type:
            clauses.append(f'issuetype = "{_jql_value(issue_type)}"')
        jql = " AND ".join(clauses) + " ORDER BY updated DESC"
        return self.jira_issues(jql, limit)

    def find_user(self, query: str) -> dict[str, Any] | None:
        """``me`` is the account of the API token; other names are searched among assignees.

        Jira's search also returns partial matches ("Nguyen Van X" finds "Nguyen Nhat Anh"),
        so every word typed must appear in the display name. Several matches return
        ``{"candidates": [...]}`` so the user can say which one.
        """
        if query.strip().lower() == "me":
            me = self._call("GET", "/rest/api/3/myself")
            return {"account_id": me["accountId"], "name": me.get("displayName", "")}
        users = self._call(
            "GET",
            "/rest/api/3/user/assignable/search",
            params={"project": self.project_key, "query": query, "maxResults": 20},
        )
        users = users if isinstance(users, list) else []
        people = [
            {"account_id": u["accountId"], "name": u.get("displayName", "")}
            for u in users
            if u.get("active", True)
        ]
        return match_person(query, people)

    def transitions(self, key: str) -> list[dict[str, str]]:
        """Transitions the workflow allows from the issue's current status."""
        body = self._call("GET", f"/rest/api/3/issue/{key}/transitions")
        return [
            {
                "id": str(t["id"]),
                "name": t.get("name", ""),
                "to": _status_name(t.get("to") or {}),
                "category": ((t.get("to") or {}).get("statusCategory") or {}).get("key", ""),
            }
            for t in body.get("transitions", [])
        ]

    def update_issue(
        self,
        key: str,
        assignee_id: str | None = None,
        priority: str | None = None,
        transition_id: str | None = None,
        comment: str | None = None,
    ) -> None:
        """Apply the changes in one go (fields, then transition, then comment)."""
        fields: dict[str, Any] = {}
        if assignee_id is not None:
            fields["assignee"] = {"accountId": assignee_id} if assignee_id else None
        if priority:
            fields["priority"] = {"name": priority}
        if fields:
            self._call("PUT", f"/rest/api/3/issue/{key}", json={"fields": fields})
        if transition_id:
            self._call(
                "POST",
                f"/rest/api/3/issue/{key}/transitions",
                json={"transition": {"id": transition_id}},
            )
        if comment:
            self._call(
                "POST", f"/rest/api/3/issue/{key}/comment", json={"body": text_to_adf(comment)}
            )

    def can_delete(self, key: str) -> bool:
        """Whether the token's account holds the Delete issues permission on ``key``."""
        body = self._call(
            "GET",
            "/rest/api/3/mypermissions",
            params={"issueKey": key, "permissions": "DELETE_ISSUES"},
        )
        return bool(body.get("permissions", {}).get("DELETE_ISSUES", {}).get("havePermission"))

    def delete_issue(self, key: str) -> None:
        """Delete the issue (needs the Delete issues permission on the project)."""
        self._call("DELETE", f"/rest/api/3/issue/{key}")

    def recent_issues(self, days: int) -> list[dict[str, Any]]:
        """Issues of the project updated in the last ``days`` days, newest first."""
        jql = f"project = {self.project_key} AND updated >= -{int(days)}d ORDER BY updated DESC"
        return self.jira_issues(jql, 200)

    def create_issue(
        self, summary: str, description: str, issue_type: str, labels: list[str]
    ) -> dict[str, Any]:
        """Create an issue in the project and return its key and browse URL."""
        fields = {
            "project": {"key": self.project_key},
            "summary": summary[:250],
            "issuetype": {"name": issue_type},
            "description": text_to_adf(description),
            "labels": clean_labels(labels),
        }
        body = self._call("POST", "/rest/api/3/issue", json={"fields": fields})
        key = body.get("key", "")
        return {"key": key, "url": f"{self.base_url}/browse/{key}"}


def _jira_errors(response: httpx.Response) -> str:
    """Jira's own error messages from an error response, if any."""
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    messages = list(body.get("errorMessages") or []) + list((body.get("errors") or {}).values())
    return "; ".join(str(m) for m in messages)[:300]


def _jql_value(value: str) -> str:
    """Escape a value placed inside double quotes in JQL."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


class AtlassianMock:
    """JSON simulator of Jira and Confluence (seed files + ``jira_created.json``)."""

    mode = "mock"
    _lock = threading.Lock()

    def __init__(self, folder: Path, project_key: str) -> None:
        """Create the simulator.

        Args:
            folder: Folder with ``confluence.json`` and ``jira.json``; created tickets are
                written to ``jira_created.json`` in the same folder.
            project_key: Key used for new tickets.
        """
        self.folder = folder
        self.project_key = project_key
        self.created_file = folder / "jira_created.json"
        # edits and deletions of seed issues; the seed jira.json itself is never rewritten
        self.changes_file = folder / "jira_changes.json"

    def _read(self, name: str) -> list[dict[str, Any]]:
        path = self.folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def confluence_pages(self, spaces: tuple[str, ...]) -> list[dict[str, Any]]:
        """Seed pages of ``spaces`` (all spaces when empty)."""
        pages = []
        for page in self._read("confluence.json"):
            if spaces and page.get("space", "").upper() not in spaces:
                continue
            text = html_to_text(page.get("body", ""))
            pages.append({**page, "id": str(page["id"]), "text": text})
        return pages

    MOCK_STATUSES = {
        "To Do": "new",
        "In Progress": "indeterminate",
        "In Review": "indeterminate",
        "Blocked": "indeterminate",
        "Done": "done",
    }
    ME = {"account_id": "mock-me", "name": "DevMate Demo User"}

    def _changes(self) -> dict[str, dict[str, Any]]:
        if not self.changes_file.exists():
            return {}
        return json.loads(self.changes_file.read_text(encoding="utf-8"))

    def _all_issues(self) -> list[dict[str, Any]]:
        changes = self._changes()
        issues = []
        for issue in self._read("jira.json") + self._read("jira_created.json"):
            change = changes.get(issue["key"], {})
            if change.get("deleted"):
                continue
            issues.append({"url": f"mock://jira/browse/{issue['key']}", **issue, **change})
        return issues

    def _change(self, key: str, **fields: Any) -> None:
        with self._lock:
            changes = self._changes()
            changes.setdefault(key, {}).update(fields, updated=_now())
            self.folder.mkdir(parents=True, exist_ok=True)
            self.changes_file.write_text(
                json.dumps(changes, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def search_issues(
        self,
        assignee_id: str = "",
        status_category: str = "",
        issue_type: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Filter the simulated issues like the JQL of the real client."""
        names = {"mock-me": self.ME["name"]}
        found = []
        for issue in sorted(self._all_issues(), key=lambda i: i.get("updated", ""), reverse=True):
            assignee = issue.get("assignee") or "Unassigned"
            if assignee_id == "unassigned" and assignee != "Unassigned":
                continue
            if assignee_id and assignee_id != "unassigned":
                if assignee != names.get(assignee_id, assignee_id.removeprefix("mock:")):
                    continue
            category = self.MOCK_STATUSES.get(issue.get("status", ""), "new")
            if status_category == OPEN and category == "done":
                continue
            if status_category in STATUS_CATEGORIES and category != status_category:
                continue
            if issue_type and issue.get("issue_type", "").lower() != issue_type.lower():
                continue
            found.append(issue)
        return found[:limit]

    def find_user(self, query: str) -> dict[str, Any] | None:
        """``me`` is the demo user; other names match the assignees of the seed issues."""
        if query.strip().lower() == "me":
            return dict(self.ME)
        names = {i.get("assignee") or "" for i in self._all_issues()} - {"", "Unassigned"}
        people = [{"account_id": f"mock:{name}", "name": name} for name in sorted(names)]
        return match_person(query, people)

    def transitions(self, key: str) -> list[dict[str, str]]:  # noqa: ARG002
        """Any status can be reached in the simulator."""
        return [
            {"id": name, "name": name, "to": name, "category": category}
            for name, category in self.MOCK_STATUSES.items()
        ]

    def update_issue(
        self,
        key: str,
        assignee_id: str | None = None,
        priority: str | None = None,
        transition_id: str | None = None,
        comment: str | None = None,
    ) -> None:
        """Record the changes in ``jira_changes.json``."""
        if key not in {i["key"] for i in self._all_issues()}:
            raise AtlassianError(f"Không tìm thấy ticket {key}.")
        fields: dict[str, Any] = {}
        if assignee_id is not None:
            if assignee_id == self.ME["account_id"]:
                fields["assignee"] = self.ME["name"]
            else:
                fields["assignee"] = assignee_id.removeprefix("mock:") or "Unassigned"
        if priority:
            fields["priority"] = priority
        if transition_id:
            fields["status"] = transition_id
        if comment:
            previous = self._changes().get(key, {}).get("comments", [])
            fields["comments"] = [*previous, comment]
        self._change(key, **fields)

    def can_delete(self, key: str) -> bool:  # noqa: ARG002
        """The simulator lets DevMate delete any ticket."""
        return True

    def delete_issue(self, key: str) -> None:
        """Mark the issue deleted in ``jira_changes.json``."""
        if key not in {i["key"] for i in self._all_issues()}:
            raise AtlassianError(f"Không tìm thấy ticket {key}.")
        self._change(key, deleted=True)

    def jira_issues(self, jql: str, limit: int) -> list[dict[str, Any]]:  # noqa: ARG002
        """All simulated issues (the simulator does not evaluate JQL)."""
        return self._all_issues()[:limit]

    def get_issues(self, keys: list[str]) -> list[dict[str, Any]]:
        """Simulated issues with the given keys, in the order asked."""
        by_key = {issue["key"]: issue for issue in self._all_issues()}
        return [by_key[key] for key in keys if key in by_key]

    def recent_issues(self, days: int) -> list[dict[str, Any]]:  # noqa: ARG002
        """All simulated issues: the seed data is treated as this week's activity."""
        return sorted(self._all_issues(), key=lambda i: i.get("updated", ""), reverse=True)

    def create_issue(
        self, summary: str, description: str, issue_type: str, labels: list[str]
    ) -> dict[str, Any]:
        """Append a ticket to ``jira_created.json`` and return its key."""
        with self._lock:
            created = self._read("jira_created.json")
            numbers = [
                int(i["key"].rsplit("-", 1)[1])
                for i in self._read("jira.json") + created
                if i.get("key", "").startswith(f"{self.project_key}-")
            ]
            key = f"{self.project_key}-{max(numbers, default=0) + 1}"
            created.append(
                {
                    "key": key,
                    "summary": summary[:250],
                    "description": description,
                    "issue_type": issue_type,
                    "status": "To Do",
                    "assignee": "Unassigned",
                    "priority": "Medium",
                    "labels": clean_labels(labels),
                    "updated": _now(),
                }
            )
            self.folder.mkdir(parents=True, exist_ok=True)
            self.created_file.write_text(
                json.dumps(created, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return {"key": key, "url": f"mock://jira/browse/{key}"}


def get_atlassian() -> Atlassian:
    """Return the real client when a site and token are configured, else the simulator."""
    settings = get_settings()
    if settings.atlassian_enabled:
        return AtlassianCloud(
            settings.atlassian_url,
            settings.atlassian_email,
            settings.atlassian_api_token,
            settings.jira_project_key,
        )
    return AtlassianMock(settings.atlassian_mock_dir, settings.jira_project_key)


def default_jql() -> str:
    """JQL of the issues synced into the knowledge base."""
    settings = get_settings()
    return settings.jira_jql or f"project = {settings.jira_project_key} ORDER BY updated DESC"
