"""Gradio front end: AG-UI client, per-message feedback, login and Admin tab.

Owner: Nhật Anh (N2, N4, N9, N10). Implements C7, C15, FR-06, FR-10, FR-19, FR-20, FR-22,
FR-23 (UI part), FR-25, FR-26.

* The UI never calls the graph directly: it POSTs an AG-UI request to ``AGENT_URL`` and renders
  the SSE stream. Each turn shows a collapsible "processing steps" bubble fed by ``TOOL_CALL_*``
  events, then the answer streamed from ``TEXT_MESSAGE_CONTENT`` with the route badge from
  ``RUN_FINISHED`` (C7). Errors from ``RUN_ERROR`` or a dropped connection are shown inline.
* A UUID ``trace_id`` is generated before each request. ``trace_map`` (in ``gr.State``) maps the
  message indexes of every turn to its trace, so like/dislike on an answer writes
  ``helpfulness`` 1.0 / 0.0 to exactly that trace (C15). ``session_id`` is one UUID per tab.
* Guardrails run before sending: injection attempts are blocked and scored, PII is masked.
* Action Agent (FR-17, FR-18): when the backend pauses before creating a Jira ticket, the answer
  shows a ticket preview and the Confirm / Cancel bar appears; the choice is sent back as
  ``forwardedProps.resume`` on the same thread and trace (``trace_map["pending"]``).
* Only admins see the Admin tab, and its handlers check the role again on the server side. The
  tab also manages knowledge sources: upload PDF / Word / text files and sync Jira + Confluence
  through the backend ``/admin/*`` endpoints.
* Look and feel: shadcn/ui design tokens (Blue theme) (``static/devmate.css``) and Lucide icons
  (:mod:`app.icons`).
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr
import httpx

from app import dashboard, guardrails, observability
from app.auth import get_user
from app.config import PROJECT_ROOT, get_settings
from app.graph import route_label
from app.icons import icon, icon_css, mask_rule

STEPS: dict[str, tuple[str, str]] = {
    "router": ("Định tuyến", "compass"),
    "retrieve": ("Tìm tài liệu", "search"),
    "grade_documents": ("Chấm độ liên quan", "scale"),
    "rewrite_query": ("Viết lại câu hỏi", "pen-line"),
    "plan_action": ("Lập kế hoạch", "list-checks"),
    "run_action": ("Thực hiện trên Jira", "ticket"),
}
PENDING_KEY = "pending"  # trace_map entry: trace of the turn waiting for ticket approval
BLOCKED_LABEL = "[Blocked by Guardrail]"
ROLES: dict[str, tuple[str, str]] = {
    "employee": ("Nhân viên", "user"),
    "manager": ("Quản lý", "shield-check"),
    "admin": ("Admin", "shield-alert"),
}
SUGGESTIONS = [
    "Chính sách khách sạn khi đi công tác là gì?",
    "What is the hotel lodging policy for business travel?",
    "How many days per week must I be onsite in the hybrid model?",
    "What is our Definition of Done?",
    "What are the salary bands for engineers?",
    "What is the status of DEV-105?",
    "Tạo ticket: trang đăng nhập bị lỗi trên Safari",
    "Viết báo cáo tuần cho team dev",
    "Giải thích decorator trong Python",
]
_SOURCES_RE = re.compile(r"\n\n(?:Sources|Nguồn): (.+)$", re.S)
_SECTION_ID = r"[A-Z][A-Z0-9]*-\d+"
ACCESS_CHOICES = [("Mọi người", "all"), ("Chỉ Quản lý và Admin", "manager")]

History = list[dict[str, Any]]
TraceMap = dict[str, str]
Outputs = tuple[History, str, str, TraceMap]

THEME = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="blue",
    neutral_hue="slate",
    radius_size="md",
    font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
    font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
).set(
    body_background_fill="#ffffff",
    body_background_fill_dark="#020817",
    block_border_color="#e2e8f0",
    block_border_color_dark="#1e293b",
    border_color_primary="#e2e8f0",
    border_color_primary_dark="#1e293b",
    block_shadow="0 1px 2px 0 rgb(0 0 0 / 0.05)",
    input_border_color="#e2e8f0",
    input_border_color_dark="#1e293b",
    input_border_color_focus="#3b82f6",
    input_shadow_focus="0 0 0 3px rgb(59 130 246 / 0.25)",
    button_primary_background_fill="#2563eb",
    button_primary_background_fill_hover="#1d4ed8",
    button_primary_text_color="#f8fafc",
    button_primary_background_fill_dark="#3b82f6",
    button_primary_text_color_dark="#f8fafc",
    block_title_text_weight="500",
)

CSS = "\n".join(
    [
        (Path(__file__).parent / "static" / "devmate.css").read_text(encoding="utf-8"),
        icon_css(),
        mask_rule('#dm-tabs [role="tab"]:nth-of-type(1)', "message-square"),
        mask_rule('#dm-tabs [role="tab"]:nth-of-type(2)', "layout-dashboard"),
    ]
)

WELCOME = f"""
<div class="dm-welcome">
  <div class="dm-logo">{icon("bot")}</div>
  <h2>Xin chào, mình là DevMate</h2>
  <p>Hỏi về chính sách và quy trình nội bộ của Tekora, hoặc bất kỳ câu hỏi kỹ thuật nào.
  Mỗi câu trả lời đều ghi rõ agent đã xử lý và nguồn tài liệu.</p>
</div>
"""


# --------------------------------------------------------------------------- AG-UI client
def iter_agui_events(url: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """POST an AG-UI request and yield the decoded SSE events."""
    headers = {"Accept": "text/event-stream", **backend_headers()}
    timeout = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
    with httpx.stream("POST", url, json=payload, headers=headers, timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("data:"):
                yield json.loads(line[5:].strip())


def backend_headers() -> dict[str, str]:
    """Headers proving to the backend that the request comes from this chat server."""
    token = get_settings().agent_token
    return {"Authorization": f"Bearer {token}"} if token else {}


def build_payload(
    message: str,
    session_id: str,
    trace_id: str,
    user: dict[str, Any],
    resume: dict[str, Any] | None = None,
) -> dict:
    """Build the AG-UI ``RunAgentInput`` body for one message (or one approval answer)."""
    props: dict[str, Any] = {
        "traceId": trace_id,
        "sessionId": session_id,
        "role": user.get("role", "employee"),
        "userId": user.get("user_id", "anonymous"),
    }
    if resume is not None:
        props["resume"] = resume
    messages = [{"id": str(uuid.uuid4()), "role": "user", "content": message}] if message else []
    return {
        "threadId": session_id,
        "runId": str(uuid.uuid4()),
        "messages": messages,
        "state": {},
        "tools": [],
        "context": [],
        "forwardedProps": props,
    }


def backend_url(path: str) -> str:
    """URL of another backend endpoint, next to the AG-UI one (``/agent`` -> ``/admin/...``)."""
    base = get_settings().agent_url.rstrip("/")
    return base.rsplit("/", 1)[0] + path


# --------------------------------------------------------------------------- rendering
def route_badge(route: str, note: str = "") -> str:
    """Badge containing the exact route label required by the lab (C7)."""
    if route == "blocked":
        return (
            f'<span class="dm-badge dm-badge-blocked">{icon("shield-alert")}{BLOCKED_LABEL}</span>'
        )
    kind = route if route in ("rag", "action") else "general"
    glyph = {"rag": "book-open", "action": "zap"}.get(kind, "sparkles")
    badge = f'<span class="dm-badge dm-badge-{kind}">{icon(glyph)}{route_label(route)}</span>'
    if note:
        badge += (
            f'<span class="dm-note">{icon("message-circle-question")}{html.escape(note)}</span>'
        )
    return badge


def format_answer(text: str) -> str:
    """Render the sources footer of a RAG answer as badges."""
    match = _SOURCES_RE.search(text)
    if not match:
        return text
    items = re.findall(rf"\[({_SECTION_ID})\]\s*([^,\[]*)", match.group(1))
    chips = "".join(
        f'<span class="dm-badge dm-badge-secondary" title="{html.escape(title.strip())}">'
        f"{html.escape(sec)} · {html.escape(title.strip())}</span>"
        for sec, title in items
    )
    return text[: match.start()] + f'\n\n<div class="dm-sources">{icon("file-text")}{chips}</div>'


def describe_step(name: str, result: dict[str, Any]) -> str:
    """One-line summary of a finished step, from its ``TOOL_CALL_RESULT``."""
    if name == "router":
        conf = result.get("confidence") or 0.0
        return f"{result.get('route')} · tin cậy {conf:.0%}"
    if name == "retrieve":
        found = list(dict.fromkeys(result.get("retrieved") or []))
        return f"{len(found)} mục: {', '.join(found)}" if found else "không tìm thấy"
    if name == "grade_documents":
        relevant = list(dict.fromkeys(result.get("relevant") or []))
        return f"liên quan: {', '.join(relevant)}" if relevant else "không có mục liên quan"
    if name == "rewrite_query":
        return f"lần {result.get('retry_count')}: “{result.get('search_query')}”"
    if name == "plan_action":
        target = result.get("issue_key") or result.get("summary") or ""
        if result.get("tool") == "list_tickets":
            target = ""
        return f"{result.get('tool')} · {target}".strip(" ·")
    if name == "run_action":
        detail = result.get("key") or result.get("issues") or result.get("error") or ""
        return f"{result.get('status')}{f' · {detail}' if detail != '' else ''}"
    return ""


def render_ticket_preview(pending: dict[str, Any]) -> str:
    """Card previewing the Jira change waiting for approval (create, update or delete)."""
    tool = pending.get("tool", "create_ticket")
    if tool in ("update_ticket", "delete_ticket"):
        return _render_change_preview(pending, tool)
    meta = [
        ("hash", pending.get("project", "")),
        ("list-checks", pending.get("issue_type", "")),
    ]
    if pending.get("estimate_days") is not None:
        meta.append(
            ("gauge", f"{pending['estimate_days']:g} ngày · {pending.get('story_points')} SP")
        )
    chips = "".join(
        f'<span class="dm-badge dm-badge-secondary">{icon(g)}{html.escape(str(v))}</span>'
        for g, v in meta
        if v
    )
    title = html.escape(pending.get("summary", ""))
    desc = "<br>".join(html.escape(line) for line in pending.get("description", "").splitlines())
    return (
        '<div class="dm-ticket">'
        f'<div class="dm-ticket-head">{icon("ticket")}{title}</div>'
        f'<div class="dm-ticket-meta">{chips}</div>'
        f'<div class="dm-ticket-desc">{desc}</div>'
        "</div>"
    )


def _render_change_preview(pending: dict[str, Any], tool: str) -> str:
    """Card for an update (before → after rows) or a deletion (red warning)."""
    target = pending.get("target") or {}
    key = html.escape(pending.get("key") or target.get("key", ""))
    title = html.escape(target.get("summary", ""))
    chips = "".join(
        f'<span class="dm-badge dm-badge-secondary">{icon(g)}{html.escape(str(v))}</span>'
        for g, v in (
            ("list-checks", target.get("issue_type", "")),
            ("activity", target.get("status", "")),
            ("user", target.get("assignee", "")),
        )
        if v
    )
    if tool == "delete_ticket":
        body = (
            f'<div class="dm-ticket-warning">{icon("triangle-alert")}'
            "Ticket sẽ bị xoá vĩnh viễn trên Jira, không khôi phục được.</div>"
        )
        return (
            '<div class="dm-ticket dm-ticket-danger">'
            f'<div class="dm-ticket-head">{icon("trash-2")}Xoá {key}: {title}</div>'
            f'<div class="dm-ticket-meta">{chips}</div>{body}</div>'
        )
    rows = "".join(
        f'<div class="dm-row"><span>{html.escape(c.get("label", ""))}</span><span>'
        + (f'<s class="dm-before">{html.escape(c["before"])}</s> → ' if c.get("before") else "")
        + f"<strong>{html.escape(c.get('after', ''))}</strong></span></div>"
        for c in pending.get("changes", [])
    )
    return (
        '<div class="dm-ticket">'
        f'<div class="dm-ticket-head">{icon("pencil")}Cập nhật {key}: {title}</div>'
        f'<div class="dm-ticket-meta">{chips}</div>'
        f'<div class="dm-ticket-changes">{rows}</div>'
        "</div>"
    )


def render_steps(steps: list[dict[str, Any]]) -> str:
    """HTML body of the collapsible processing-steps bubble."""
    if not steps:
        return f'<div class="dm-step">{icon("loader", "dm-spin")}Đang khởi động…</div>'
    lines = []
    for step in steps:
        label, glyph = STEPS.get(step["name"], (step["name"], "chevron-right"))
        state = icon("circle-check", "dm-ok") if step["done"] else icon("loader", "dm-spin")
        lines.append(
            f'<div class="dm-step">{state}{icon(glyph)}<strong>{label}</strong>'
            f'<span class="dm-step-detail">{html.escape(step["detail"])}</span></div>'
        )
    return "".join(lines)


def render_details(result: dict[str, Any] | None, trace_id: str = "") -> str:
    """Card with the routing details of the last turn (sidebar)."""
    head = (
        f'<div class="dm-card-title">{icon("route")}Chi tiết lượt gần nhất</div>'
        '<p class="dm-card-desc">Router, độ tin cậy và nguồn của câu trả lời.</p>'
    )
    if not result:
        empty = f'<div class="dm-empty">{icon("activity")}Gửi một câu hỏi để xem chi tiết.</div>'
        return f'<div class="dm-card">{head}{empty}</div>'
    conf = float(result.get("confidence") or 0.0)
    sources = result.get("sources") or []
    chips = "".join(
        f'<span class="dm-badge dm-badge-secondary">{html.escape(s)}</span>' for s in sources
    )
    rows = [
        ("gauge", "Độ tin cậy", f"{conf:.0%}"),
        ("file-text", "Nguồn", chips or "—"),
        ("refresh-cw", "Viết lại câu hỏi", str(result.get("retry_count", 0))),
        ("git-compare", "Prompt router", html.escape(str(result.get("prompt_version") or "—"))),
        ("hash", "Trace", f'<span class="dm-mono">{html.escape(trace_id[:8])}</span>'),
    ]
    action = result.get("action") or {}
    if result.get("pending_action"):
        rows.insert(1, ("ticket", "Jira", "chờ xác nhận"))
    elif action.get("tool"):
        value = action.get("key") or action.get("status", "")
        rows.insert(
            1, ("ticket", "Jira", f"{html.escape(action['tool'])} · {html.escape(str(value))}")
        )
    body = "".join(
        f'<div class="dm-row"><span>{icon(g)}{k}</span><span>{v}</span></div>' for g, k, v in rows
    )
    progress = f'<div class="dm-progress"><div style="width:{conf * 100:.0f}%"></div></div>'
    reason = html.escape(str(result.get("reason") or ""))
    quote = f'<div class="dm-quote">{reason}</div>' if reason else ""
    badge = route_badge(result.get("route", "general"))
    return f'<div class="dm-card">{head}<div>{badge}</div>{progress}{body}{quote}</div>'


def render_header(user: dict[str, Any]) -> str:
    """Name, role badge, avatar and sign-out link at the top right."""
    role = user.get("role", "employee")
    role_name, glyph = ROLES.get(role, (role, "user"))
    name = html.escape(user.get("display_name", ""))
    initials = "".join(part[0] for part in name.split()[:2]).upper() or "?"
    return (
        '<div class="dm-user">'
        f'<span class="dm-user-name">{name}</span>'
        f'<span class="dm-badge dm-badge-role-{role}">{icon(glyph)}{role_name}</span>'
        f'<div class="dm-avatar">{html.escape(initials)}</div>'
        f'<a class="dm-btn-ghost" href="/logout">{icon("log-out")}Đăng xuất</a>'
        "</div>"
    )


def alert(text: str) -> str:
    """Destructive alert box shown in a chat bubble."""
    glyph = icon("triangle-alert")
    return f'<div class="dm-alert dm-alert-destructive">{glyph}<div>{text}</div></div>'


# --------------------------------------------------------------------------- chat
def respond(
    message: str,
    history: History,
    session_id: str,
    user: dict[str, Any] | None,
    trace_map: TraceMap | None = None,
) -> Iterator[Outputs]:
    """Send one message and stream the processing steps and the answer.

    Yields:
        ``(chatbot history, textbox value, details card HTML, trace_map)``.
    """
    user = user or user_info(None)
    session_id = session_id or str(uuid.uuid4())
    history = list(history or [])
    trace_map = dict(trace_map or {})
    if not message or not message.strip():
        yield history, "", render_details(None), trace_map
        return
    trace_map.pop(PENDING_KEY, None)  # a new question abandons a pending ticket approval

    trace_id = observability.new_trace_id()
    injection = guardrails.find_injection(message)
    if injection:
        observability.log_blocked_input(
            trace_id, session_id, user["user_id"], guardrails.mask_pii(message), injection
        )
        reply = alert(
            "<strong>Yêu cầu bị chặn.</strong> Phát hiện dấu hiệu prompt injection "
            f"(“{html.escape(injection)}”)."
        )
        history += [
            {"role": "user", "content": html.escape(message)},
            {"role": "assistant", "content": f"{reply}\n\n{route_badge('blocked')}"},
        ]
        trace_map[str(len(history) - 1)] = trace_id
        yield history, "", render_details(None), trace_map
        return

    masked = guardrails.mask_pii(message)
    user_content = html.escape(masked)
    if masked != message:
        user_content += f'<br><span class="dm-note">{icon("lock")}Đã che thông tin cá nhân</span>'
    payload = build_payload(masked, session_id, trace_id, user)
    yield from _stream_turn(history, trace_map, trace_id, user_content, payload)


def confirm_action(
    approved: bool,
    history: History,
    session_id: str,
    user: dict[str, Any] | None,
    trace_map: TraceMap | None = None,
) -> Iterator[Outputs]:
    """Answer the pending ticket approval (Confirm / Cancel) and stream the outcome.

    The resume request reuses the trace of the paused turn, so the approval and the created
    ticket appear in the same Langfuse trace.
    """
    user = user or user_info(None)
    history = list(history or [])
    trace_map = dict(trace_map or {})
    trace_id = trace_map.pop(PENDING_KEY, "")
    if not trace_id or not session_id:
        yield history, "", render_details(None), trace_map
        return
    label = "Xác nhận thao tác Jira" if approved else "Huỷ thao tác Jira"
    glyph = icon("check" if approved else "x")
    payload = build_payload("", session_id, trace_id, user, resume={"approved": bool(approved)})
    yield from _stream_turn(history, trace_map, trace_id, f"{glyph}{label}", payload)


def _stream_turn(
    history: History,
    trace_map: TraceMap,
    trace_id: str,
    user_content: str,
    payload: dict[str, Any],
) -> Iterator[Outputs]:
    """POST one AG-UI request and render its steps and answer into the chat history."""
    steps: list[dict[str, Any]] = []
    calls: dict[str, int] = {}
    history += [
        {"role": "user", "content": user_content},
        {
            "role": "assistant",
            "content": render_steps(steps),
            "metadata": {"title": "Các bước xử lý", "status": "pending"},
        },
    ]
    steps_index = len(history) - 1
    # Gradio groups the steps bubble and the answer into one message group and may report
    # either index on like/dislike, so both point to this turn's trace.
    trace_map[str(steps_index)] = trace_id
    yield history, "", render_details(None), trace_map

    text, answer_index, finished, result = "", None, False, None

    def _set_answer(content: str) -> None:
        nonlocal answer_index
        if answer_index is None:
            history.append({"role": "assistant", "content": content})
            answer_index = len(history) - 1
            trace_map[str(answer_index)] = trace_id
        else:
            history[answer_index] = {"role": "assistant", "content": content}

    def _close_steps() -> None:
        history[steps_index] = {
            "role": "assistant",
            "content": render_steps(steps),
            "metadata": {"title": f"Các bước xử lý · {len(steps)}", "status": "done"},
        }

    try:
        for event in iter_agui_events(get_settings().agent_url, payload):
            kind = event.get("type")
            if kind == "TOOL_CALL_START":
                calls[event.get("toolCallId", "")] = len(steps)
                steps.append({"name": event.get("toolCallName", ""), "done": False, "detail": ""})
            elif kind == "TOOL_CALL_RESULT":
                index = calls.get(event.get("toolCallId", ""))
                if index is not None:
                    try:
                        data = json.loads(event.get("content") or "{}")
                    except json.JSONDecodeError:
                        data = {}
                    steps[index].update(done=True, detail=describe_step(steps[index]["name"], data))
            elif kind == "TOOL_CALL_END":
                index = calls.get(event.get("toolCallId", ""))
                if index is not None:
                    steps[index]["done"] = True
            elif kind == "TEXT_MESSAGE_CONTENT":
                text += event.get("delta", "")
                _set_answer(text + " ▍")
            elif kind == "RUN_FINISHED":
                finished = True
                result = event.get("result") or {}
                note = "cần làm rõ câu hỏi" if result.get("needs_clarification") else ""
                badge = route_badge(result.get("route", "general"), note)
                pending = result.get("pending_action")
                preview = render_ticket_preview(pending) if pending else ""
                if pending:
                    trace_map[PENDING_KEY] = trace_id
                # the backend may have removed made-up citations and added the sources after the
                # text was streamed, so its final answer replaces the streamed draft
                answer = result.get("response") or text
                _set_answer(f"{format_answer(answer)}{preview}\n\n{badge}")
                _close_steps()
            elif kind == "RUN_ERROR":
                finished = True
                error = alert(f"<strong>Lỗi:</strong> {html.escape(str(event.get('message')))}")
                _set_answer((text + "\n\n" if text else "") + error)
                _close_steps()
            if kind and kind.startswith("TOOL_CALL") and not finished:
                history[steps_index]["content"] = render_steps(steps)
            yield history, "", render_details(result, trace_id), trace_map
        if not finished:
            raise httpx.RemoteProtocolError("stream ended before RUN_FINISHED")
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        error = alert(
            f"<strong>Mất kết nối tới backend</strong> ({type(exc).__name__}). "
            "Kiểm tra <code>python -m app.server</code> rồi thử lại."
        )
        _set_answer((text + "\n\n" if text else "") + error)
        _close_steps()
        yield history, "", render_details(result, trace_id), trace_map


def approval_visibility(trace_map: TraceMap | None) -> Any:
    """Show the Confirm / Cancel bar only while a ticket waits for approval."""
    return gr.update(visible=bool((trace_map or {}).get(PENDING_KEY)))


def on_like(data: gr.LikeData, trace_map: TraceMap | None) -> None:
    """Like / dislike on an answer bubble → ``helpfulness`` 1.0 / 0.0 on that answer's trace."""
    index = data.index[0] if isinstance(data.index, (list, tuple)) else data.index
    trace_id = (trace_map or {}).get(str(index), "")
    if data.liked is None or data.liked == "":  # feedback removed
        return
    liked = data.liked is True or data.liked == "Like"
    gr.Info(send_feedback(1.0 if liked else 0.0, trace_id))


def pick_example(evt: gr.SelectData) -> str:
    """Put the clicked suggestion card into the textbox."""
    value = evt.value
    return value.get("text", "") if isinstance(value, dict) else str(value)


def send_feedback(value: float, trace_id: str) -> str:
    """Write the feedback score and return a message for the user."""
    if not trace_id:
        return "Chưa có câu trả lời nào để đánh giá."
    if observability.log_feedback(trace_id, value):
        verdict = "hữu ích" if value == 1.0 else "chưa tốt"
        return f"Đã ghi nhận: {verdict} (helpfulness = {value:.1f}, trace {trace_id[:8]})"
    return "Không ghi được phản hồi (Langfuse chưa bật hoặc trace ID không hợp lệ)."


def user_info(username: str | None) -> dict[str, Any]:
    """Return the session user as a plain dict for ``gr.State``."""
    user = get_user(username)
    return {
        "username": user.username,
        "user_id": user.user_id,
        "role": user.role,
        "display_name": user.display_name,
    }


def on_load(request: gr.Request) -> tuple[str, dict[str, Any], str, Any]:
    """Initialise a browser tab: new session UUID, logged-in user, Admin tab visibility."""
    user = user_info(getattr(request, "username", None))
    return str(uuid.uuid4()), user, render_header(user), gr.update(visible=user["role"] == "admin")


def clear_chat() -> tuple[History, str, str, TraceMap, Any]:
    """Start a new conversation (new session UUID, so the backend memory starts empty)."""
    return [], str(uuid.uuid4()), render_details(None), {}, gr.update(visible=False)


# --------------------------------------------------------------------------- admin
def _require_admin(user: dict[str, Any] | None) -> None:
    if not user or user.get("role") != "admin":
        raise gr.Error("Chỉ Admin được dùng chức năng này.")


def render_stats(data: dict[str, Any]) -> str:
    """Stat cards at the top of the Admin tab."""
    feedback = data["feedback"]
    total_cost = sum(row[2] for row in data["cost_by_route"])
    per_turn = total_cost / max(1, data["turns"])
    ratio = "–" if feedback["up_ratio"] is None else f"{feedback['up_ratio']:.0%}"
    cards = [
        ("Lượt hỏi", "activity", f"{data['turns']}", "trong khoảng thời gian đã chọn"),
        ("Tổng chi phí", "dollar-sign", f"${total_cost:.4f}", f"${per_turn:.5f} mỗi lượt"),
        ("Phản hồi", "thumbs-up", f"{feedback['up']} / {feedback['down']}", "hữu ích / chưa tốt"),
        ("Tỉ lệ hài lòng", "smile", ratio, "trên các lượt được đánh giá"),
    ]
    body = "".join(
        f'<div class="dm-stat"><div class="dm-stat-head"><span>{title}</span>{icon(glyph)}</div>'
        f'<div class="dm-stat-value">{value}</div><div class="dm-stat-sub">{sub}</div></div>'
        for title, glyph, value, sub in cards
    )
    warning = alert(html.escape(data["error"])) if data["error"] else ""
    return f'{warning}<div class="dm-stats">{body}</div>'


def refresh_dashboard(days: float, user: dict[str, Any] | None) -> tuple[str, Any, Any, Any]:
    """Load Admin dashboard numbers from Langfuse (admin only)."""
    _require_admin(user)
    data = dashboard.build_dashboard(int(days))
    return (
        render_stats(data),
        data["cost_by_route"],
        data["satisfaction_by_prompt"],
        data["router_accuracy"],
    )


def run_router_improvement(user: dict[str, Any] | None) -> str:
    """Run the router self-improvement script and return its output (admin only)."""
    _require_admin(user)
    script = PROJECT_ROOT / "scripts" / "improve_router.py"
    try:
        done = subprocess.run(  # noqa: S603 - fixed command, no user input
            [sys.executable, str(script), "improve", "--mine-testset"],
            capture_output=True,
            text=True,
            timeout=900,
            cwd=PROJECT_ROOT,
        )
    except subprocess.TimeoutExpired:
        return "Quá thời gian chạy (15 phút)."
    return (done.stdout + done.stderr)[-4000:]


def render_source_status(data: dict[str, Any] | None, error: str = "") -> str:
    """Badges describing where Jira / Confluence data comes from."""
    if error:
        return alert(html.escape(error))
    if not data:
        return ""
    cloud = data.get("atlassian_mode") == "cloud"
    mode = (
        f'<span class="dm-badge dm-badge-rag">{icon("cloud")}Atlassian Cloud · '
        f"{html.escape(data.get('atlassian_url', ''))}</span>"
        if cloud
        else f'<span class="dm-badge dm-badge-secondary">{icon("database")}Giả lập JSON '
        "(chưa cấu hình ATLASSIAN_API_TOKEN)</span>"
    )
    spaces = ", ".join(data.get("confluence_spaces", []))
    manager = ", ".join(data.get("confluence_manager_spaces", []))
    return (
        f'<div class="dm-source-status">{mode}'
        f'<span class="dm-badge dm-badge-secondary">{icon("ticket")}Jira '
        f"{html.escape(data.get('jira_project', ''))}</span>"
        f'<span class="dm-badge dm-badge-secondary">{icon("book-open")}Confluence '
        f"{html.escape(spaces)}{f' · chỉ Quản lý: {html.escape(manager)}' if manager else ''}"
        "</span></div>"
    )


def _source_rows(data: dict[str, Any]) -> list[list[Any]]:
    return [[r["source"], r["sections"], r["chunks"], r["access"]] for r in data.get("sources", [])]


def refresh_sources(user: dict[str, Any] | None) -> tuple[str, Any]:
    """Load the knowledge sources table from the backend (admin only)."""
    _require_admin(user)
    try:
        response = httpx.get(backend_url("/admin/sources"), headers=backend_headers(), timeout=10)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return render_source_status(None, f"Không gọi được backend: {exc}"), []
    data = response.json()
    return render_source_status(data), _source_rows(data)


def _sync_counts(counts: dict[str, Any]) -> str:
    """Describe one source's sync result: chunk counts, or the error that stopped it."""
    if "error" in counts:
        return f'<span class="dm-sync-error">Lỗi: {html.escape(str(counts["error"]))}</span>'
    return f"{counts['total']} chunk · +{counts['added']} / −{counts['deleted']}"


def sync_atlassian(user: dict[str, Any] | None) -> tuple[str, str, Any]:
    """Sync Jira and Confluence now (admin only)."""
    _require_admin(user)
    try:
        response = httpx.post(backend_url("/admin/sync"), headers=backend_headers(), timeout=300)
    except httpx.HTTPError as exc:
        return alert(f"Không gọi được backend: {html.escape(str(exc))}"), *refresh_sources(user)
    if response.status_code != 200:
        detail = response.json().get("detail", response.text) if response.content else ""
        return alert(f"Đồng bộ thất bại: {html.escape(str(detail))}"), *refresh_sources(user)
    data = response.json()
    rows = [
        (name, data[name]) for name in ("confluence", "jira") if isinstance(data.get(name), dict)
    ]
    body = "".join(
        f'<div class="dm-row"><span>{icon("book-open" if n == "confluence" else "ticket")}'
        f"{n.title()}</span><span>{_sync_counts(c)}</span></div>"
        for n, c in rows
    )
    done = icon("circle-check", "dm-ok")
    head = (
        f'<div class="dm-card-title">{done}Đã đồng bộ ({html.escape(str(data.get("mode")))})</div>'
    )
    return f'<div class="dm-card">{head}{body}</div>', *refresh_sources(user)


def upload_documents(
    files: list[Any] | None, access: str, user: dict[str, Any] | None
) -> tuple[str, str, Any, None]:
    """Send uploaded PDF / Word / text files to the backend for indexing (admin only)."""
    _require_admin(user)
    if not files:
        return alert("Chọn ít nhất một file."), *refresh_sources(user), None
    parts = []
    handles = []
    try:
        for item in files:
            path = Path(item if isinstance(item, str) else getattr(item, "name", str(item)))
            handle = path.open("rb")
            handles.append(handle)
            parts.append(("files", (path.name, handle, "application/octet-stream")))
        response = httpx.post(
            backend_url("/admin/upload"),
            files=parts,
            data={"access": access},
            headers=backend_headers(),
            timeout=300,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return alert(f"Tải lên thất bại: {html.escape(str(exc))}"), *refresh_sources(user), None
    finally:
        for handle in handles:
            handle.close()
    lines = []
    for item in response.json().get("files", []):
        name = html.escape(item.get("file", ""))
        if item.get("ok"):
            detail = f"{html.escape(item['section_id'])} · {item['total']} chunk · {item['access']}"
            lines.append(
                f'<div class="dm-row"><span>{icon("circle-check", "dm-ok")}{name}</span>'
                f"<span>{detail}</span></div>"
            )
        else:
            lines.append(
                f'<div class="dm-row"><span>{icon("triangle-alert")}{name}</span>'
                f"<span>{html.escape(item.get('error', ''))}</span></div>"
            )
    head = f'<div class="dm-card-title">{icon("upload")}Kết quả tải lên</div>'
    card = f'<div class="dm-card dm-upload-report">{head}{"".join(lines)}</div>'
    return card, *refresh_sources(user), None


def _section(glyph: str, title: str) -> gr.HTML:
    return gr.HTML(f'<div class="dm-section-title">{icon(glyph)}{title}</div>', padding=False)


# --------------------------------------------------------------------------- layout
def build_ui() -> gr.Blocks:
    """Build the Gradio Blocks app (pass ``THEME`` and ``CSS`` to ``launch``)."""
    with gr.Blocks(title="DevMate – Tekora Software") as demo:
        session_id = gr.State("")
        user = gr.State(None)
        trace_map = gr.State({})

        with gr.Row(elem_id="dm-header"):
            gr.HTML(
                f'<div class="dm-brand"><div class="dm-logo">{icon("bot")}</div><div>'
                '<p class="dm-title">DevMate</p>'
                '<p class="dm-sub">Trợ lý tri thức nội bộ · Tekora Software</p></div></div>',
                padding=False,
            )
            header = gr.HTML(padding=False)

        with gr.Tabs(elem_id="dm-tabs"):
            with gr.Tab("Trò chuyện"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=7):
                        chatbot = gr.Chatbot(
                            height=580,
                            show_label=False,
                            placeholder=WELCOME,
                            examples=[{"text": s} for s in SUGGESTIONS[:4]],
                            feedback_options=("Like", "Dislike"),
                            buttons=["copy"],
                            layout="bubble",
                            elem_id="dm-chat",
                        )
                        with gr.Row():
                            box = gr.Textbox(
                                placeholder="Hỏi DevMate điều gì đó…",
                                show_label=False,
                                container=False,
                                autofocus=True,
                                scale=9,
                                elem_id="dm-input",
                            )
                            send = gr.Button(
                                "Gửi",
                                variant="primary",
                                scale=1,
                                min_width=96,
                                elem_classes=["dm-i-send"],
                            )
                        with gr.Row(visible=False, elem_id="dm-approval") as approval_bar:
                            gr.HTML(
                                f'<div class="dm-approval-text">{icon("ticket")}DevMate đang chờ '
                                "bạn xác nhận trước khi tạo, sửa hoặc xoá ticket Jira.</div>",
                                padding=False,
                            )
                            approve = gr.Button(
                                "Xác nhận",
                                variant="primary",
                                size="sm",
                                elem_classes=["dm-i-check"],
                            )
                            reject = gr.Button(
                                "Huỷ", variant="secondary", size="sm", elem_classes=["dm-i-x"]
                            )
                    with gr.Column(scale=3, min_width=290):
                        details = gr.HTML(render_details(None), padding=False, elem_id="dm-details")
                        new_chat = gr.Button(
                            "Cuộc trò chuyện mới", variant="secondary", elem_classes=["dm-i-plus"]
                        )
                        with gr.Column(elem_classes=["dm-panel"]):
                            gr.HTML(
                                f'<div class="dm-panel-head">{icon("lightbulb")}Gợi ý</div>',
                                padding=False,
                            )
                            quick = [
                                gr.Button(
                                    s,
                                    size="sm",
                                    variant="secondary",
                                    elem_classes=["dm-suggest", "dm-i-chevron-right"],
                                )
                                for s in SUGGESTIONS
                            ]
                        gr.HTML(
                            f'<div class="dm-hint">{icon("lock")}<span>Thông tin cá nhân được che '
                            "trước khi gửi. Đánh giá từng câu trả lời bằng nút like / dislike "
                            "bên dưới câu trả lời.</span></div>",
                            padding=False,
                        )

            with gr.Tab("Quản trị", visible=False) as admin_tab:
                with gr.Row(equal_height=False, elem_id="dm-admin-bar"):
                    days = gr.Slider(
                        1, 30, value=7, step=1, label="Khoảng thời gian (ngày)", scale=4
                    )
                    refresh = gr.Button(
                        "Tải số liệu",
                        variant="primary",
                        scale=1,
                        min_width=150,
                        elem_classes=["dm-i-refresh-cw"],
                    )
                stats = gr.HTML(padding=False)
                _section("dollar-sign", "Chi phí theo route")
                cost_table = gr.Dataframe(
                    headers=["route", "queries", "total USD", "avg USD/query", "avg latency s"],
                    show_label=False,
                )
                with gr.Row():
                    with gr.Column():
                        _section("smile", "Mức hài lòng theo phiên bản prompt router")
                        satisfaction = gr.Dataframe(
                            headers=["router prompt", "rated turns", "like ratio"],
                            show_label=False,
                        )
                    with gr.Column():
                        _section("gauge", "Độ chính xác router (eval/results)")
                        accuracy = gr.Dataframe(
                            headers=["router prompt", "accuracy", "questions", "file"],
                            show_label=False,
                        )
                _section("database", "Nguồn dữ liệu (tài liệu, Confluence, Jira)")
                source_status = gr.HTML(padding=False)
                sources_table = gr.Dataframe(
                    headers=["source", "sections", "chunks", "access"],
                    show_label=False,
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        uploads = gr.File(
                            label="Tài liệu PDF / Word / văn bản",
                            file_count="multiple",
                            file_types=[".pdf", ".docx", ".txt", ".md"],
                        )
                        access = gr.Radio(
                            ACCESS_CHOICES, value="all", label="Ai được đọc các tài liệu này?"
                        )
                        upload = gr.Button(
                            "Tải lên và lập chỉ mục",
                            variant="primary",
                            elem_classes=["dm-i-upload"],
                        )
                    with gr.Column(scale=2):
                        sync = gr.Button(
                            "Đồng bộ Jira và Confluence",
                            variant="secondary",
                            elem_classes=["dm-i-refresh-cw"],
                        )
                        source_log = gr.HTML(padding=False)
                with gr.Accordion("Vòng tự cải thiện router", open=False):
                    gr.Markdown(
                        "Sinh prompt v2 từ các ca thất bại, chỉ chấp nhận khi độ chính xác ≥ v1 "
                        "và không có câu nào bị hồi quy. Có thể mất vài phút."
                    )
                    improve = gr.Button(
                        "Chạy cải thiện router (v1 → v2)",
                        variant="secondary",
                        elem_classes=["dm-i-sparkles"],
                    )
                    improve_log = gr.Code(label="Kết quả", language=None)

        chat_in = [box, chatbot, session_id, user, trace_map]
        chat_out = [chatbot, box, details, trace_map]

        def chat(event: Any, fn: Any = respond, inputs: list[Any] | None = None) -> None:
            event(fn, inputs or chat_in, chat_out).then(
                approval_visibility, trace_map, approval_bar
            )

        chat(send.click)
        chat(box.submit)
        chatbot.example_select(pick_example, None, box).then(respond, chat_in, chat_out).then(
            approval_visibility, trace_map, approval_bar
        )
        for button in quick:
            button.click(lambda q: q, button, box).then(respond, chat_in, chat_out).then(
                approval_visibility, trace_map, approval_bar
            )
        approve_in = [gr.State(True), chatbot, session_id, user, trace_map]
        reject_in = [gr.State(False), chatbot, session_id, user, trace_map]
        approve.click(lambda: gr.update(visible=False), None, approval_bar).then(
            confirm_action, approve_in, chat_out
        )
        reject.click(lambda: gr.update(visible=False), None, approval_bar).then(
            confirm_action, reject_in, chat_out
        )
        chatbot.like(on_like, trace_map, None)
        new_chat.click(clear_chat, None, [chatbot, session_id, details, trace_map, approval_bar])
        refresh.click(
            refresh_dashboard, [days, user], [stats, cost_table, satisfaction, accuracy]
        ).then(refresh_sources, user, [source_status, sources_table])
        upload.click(
            upload_documents,
            [uploads, access, user],
            [source_log, source_status, sources_table, uploads],
        )
        sync.click(sync_atlassian, user, [source_log, source_status, sources_table])
        improve.click(run_router_improvement, user, improve_log)
        demo.load(on_load, None, [session_id, user, header, admin_tab])
    return demo
