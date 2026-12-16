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
            raise AtlassianError(
                f"Atlassian từ chối truy cập (HTTP {response.status_code}): kiểm tra "
                "ATLASSIAN_EMAIL / ATLASSIAN_API_TOKEN và quyền trên project/space."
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

    def _all_issues(self) -> list[dict[str, Any]]:
        issues = self._read("jira.json") + self._read("jira_created.json")
        return [{"url": f"mock://jira/browse/{i['key']}", **i} for i in issues]

    def jira_issues(self, jql: str, limit: int) -> list[dict[str, Any]]:  # noqa: ARG002
        """All simulated issues (the simulator does not evaluate JQL)."""
        return self._all_issues()[:limit]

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
