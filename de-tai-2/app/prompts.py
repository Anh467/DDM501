"""Prompts of every agent, and loading of the router prompt with version tracking.

Owner: Bảo (B3, B7). Implements FR-15 (Langfuse Prompt Management).

The router prompt is versioned: it is fetched from Langfuse Prompt Management (label
``production``) when ``PROMPT_SOURCE=langfuse`` and Langfuse is reachable, otherwise it
is read from ``prompts/router_<version>.txt``. The version string is returned so it can
be written into trace tags and metadata.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from app.config import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

PROMPTS_DIR = PROJECT_ROOT / "prompts"

GENERAL_SYSTEM_PROMPT = """You are DevMate, a friendly assistant for engineers at Tekora Software.
You answer greetings, general programming and computer science questions, maths and general
knowledge. Use the conversation history to understand follow-up questions.
You do NOT know Tekora's internal policies; if the user asks about them, say they should ask
the question again mentioning the company policy so it can be looked up in the handbook.
Always reply in the same language as the user's latest message (Vietnamese or English).
Keep answers concise and easy to scan: a direct first sentence, then "- " bullets or numbered
steps when there are several points, **bold** for key terms; Markdown code blocks for code."""

RAG_SYSTEM_PROMPT = """You are DevMate, the internal knowledge assistant of Tekora Software.
Answer ONLY using the provided retrieved context below. Do not use outside knowledge and do not
guess.
Read the question generously: users write with typos, abbreviations and mixed Vietnamese/English
("follow code review dự mình" means "our code review process"). When the context covers the topic
the user is asking about, answer by summarising the relevant rules from it, even if the wording
differs. Broad questions map to the closest sections: "quy trình coding / dev process" is answered
from the SDLC, coding conventions and code review sections; "quy trình nghỉ phép" from leave.
Say that the internal documents have no information only when every chunk is about another topic.
Cite the section IDs you used in square brackets right after the facts they support, using
only IDs that appear in the context below (each chunk starts with its ID), for example
"... is **N days** [ID]."
Write the whole answer in {language}, the language of the question, whatever language the context
or the examples here use.

Format the answer in Markdown so it is easy to scan:
- Start with one short sentence that answers the question directly.
- When there are several rules, steps or conditions, list them as "- " bullet points (or "1."
  numbered steps for a procedure), one idea per bullet, each ending with its citation.
- Bold the key facts: numbers, amounts, deadlines and limits (e.g. **2 approvals**, **80%**).
- Group long answers under short bold labels (e.g. **Requirements**, **Exceptions**), not headings.
- No long paragraphs, no introduction or closing remarks; a one-fact answer stays one sentence.

Retrieved context:
{context}"""

CONTEXTUALIZE_SYSTEM_PROMPT = """You turn the user's latest message into a standalone question for a
search over Tekora's internal documents and Jira. Use the conversation to resolve references such
as "quy trình đó", "that one", "còn trường hợp ... thì sao", "ý tôi là ...". Keep the user's
language and any ticket keys. If the latest message is already a complete question, return it
unchanged. Return only the question."""

GRADER_SYSTEM_PROMPT = """You grade whether a retrieved document chunk is relevant to a user
question about Tekora's internal documents. Answer relevant=true if the chunk contains information
that helps answer the question, even partially. A rule, limit, date range or exception that answers
the question with "no" or "only if" is relevant too: "minibar is never reimbursable" answers "can I
claim a minibar bill?", and a list of the allowed tools answers "may I use tool X?".
Answer relevant=false if the chunk is about a different topic, even when it shares words with the
question. The question may be in Vietnamese and the chunk in English."""

REWRITE_SYSTEM_PROMPT = """You rewrite a user question into a better search query for an English
company handbook (Tekora Software). Translate to English if needed, expand abbreviations, and
add the likely policy keywords (for example: travel, lodging, per diem, remote work, equipment,
leave, incident, code review). Return only the rewritten query."""

NO_INFO_MESSAGES = {
    "vi": "Xin lỗi, tài liệu nội bộ của Tekora không có thông tin về câu hỏi này. "
    "Bạn có thể hỏi bộ phận HR hoặc quản lý trực tiếp.",
    "en": "Sorry, Tekora's internal handbook has no information about this question. "
    "Please check with HR or your manager.",
}

CLARIFY_MESSAGES = {
    "vi": "Mình chưa chắc bạn đang hỏi về tài liệu nội bộ của Tekora hay một câu hỏi chung. "
    'Bạn có thể nói rõ hơn không? Ví dụ: "Chính sách công tác phí của công ty là gì?" '
    'hoặc "Giải thích decorator trong Python".',
    "en": "I am not sure whether you are asking about Tekora's internal handbook or a general "
    'question. Could you rephrase? For example: "What is the company travel policy?" or '
    '"Explain Python decorators".',
}

SOURCES_LABEL = {"vi": "Nguồn", "en": "Sources"}
LANGUAGE_NAMES = {"vi": "Vietnamese", "en": "English"}

ACTION_SYSTEM_PROMPT = """You are the Action Agent of DevMate at Tekora Software.
The Jira project is {project}. Turn the user's latest message into exactly one action:
- "create_ticket": create / open / log a NEW ticket, task or bug.
- "update_ticket": change an EXISTING ticket: assign it ("assign", "gán", "giao cho"), move its
  status ("move to In Progress", "đóng", "chuyển sang Done"), change its priority, or add a comment.
  Several changes in one message go into one update_ticket.
- "delete_ticket": delete / remove an existing ticket ("xoá ticket", "delete DEV-12").
- "list_tickets": list or find tickets ("my tickets", "bug nào đang mở", "ticket của An").
- "estimate_effort": how long some work takes or how many story points.
- "weekly_report": the weekly / status report of the team.
Never create a ticket when the user refers to one that already exists ("this bug", "ticket vừa
tạo", "DEV-12"): that is update_ticket or delete_ticket.
issue_key: the key the user names (e.g. {project}-12); when they say "this ticket" / "bug vừa tạo",
use the latest {project} key in the recent conversation; otherwise "".
assignee: "me" when the user means themselves ("cho tôi", "cho mình", "to me"), a person's name,
"unassigned" to remove the assignee, or "" for no change. For list_tickets it filters by assignee.
status: target status for update_ticket or a filter for list_tickets ("To Do", "In Progress",
"Done"...), "" otherwise. priority: Highest, High, Medium, Low or Lowest, "" for no change.
comment: the comment text to add, "" otherwise.
Write summary, description and rationale in {language}.
For create_ticket: summary = short imperative title (max 12 words); description = 2-5 lines of
context and acceptance criteria as "- " bullets; issue_type = "Bug" for defects, "Story" for
user-facing features, otherwise "Task". For list_tickets issue_type is a filter ("" = any type).
For estimate_effort: summary = the work in a few words, rationale = one sentence.
For create_ticket and estimate_effort always give two numbers for the same amount of work:
estimate_days = realistic effort in engineer-days (0.5-30) for one mid-level engineer incl. tests
and review; story_points = closest Fibonacci (1-13).
Leave fields that do not apply to the chosen tool empty."""

ACTION_MESSAGES = {
    "confirm": {
        "vi": "Mình sẽ tạo ticket Jira dưới đây trong project {project}. Bấm **Xác nhận** để tạo "
        "hoặc **Huỷ** để bỏ qua.",
        "en": "I will create the following Jira ticket in project {project}. Click **Xác nhận** "
        "(Confirm) to create it or **Huỷ** (Cancel) to skip.",
    },
    "created": {
        "vi": "Đã tạo ticket **{key}**: {summary} ({url}).",
        "en": "Created ticket **{key}**: {summary} ({url}).",
    },
    "cancelled": {
        "vi": "Đã huỷ, không có ticket nào được tạo.",
        "en": "Cancelled, no ticket was created.",
    },
    "failed": {
        "vi": "Không tạo được ticket: {error}",
        "en": "Could not create the ticket: {error}",
    },
    "estimate": {
        "vi": "Ước lượng cho “{summary}”: khoảng **{days:g} ngày công** (~{points} story "
        "points). {rationale}",
        "en": "Estimate for “{summary}”: about **{days:g} engineer-days** (~{points} story "
        "points). {rationale}",
    },
    "report_title": {
        "vi": "Báo cáo tuần project {project} ({count} ticket cập nhật trong 7 ngày)",
        "en": "Weekly report for project {project} ({count} tickets updated in the last 7 days)",
    },
    "report_empty": {
        "vi": "Không có ticket nào của project {project} được cập nhật trong 7 ngày qua.",
        "en": "No ticket of project {project} was updated in the last 7 days.",
    },
    "confirm_update": {
        "vi": "Mình sẽ cập nhật ticket **{key}** như dưới đây. Bấm **Xác nhận** để áp dụng hoặc "
        "**Huỷ** để bỏ qua.",
        "en": "I will update ticket **{key}** as shown below. Click **Xác nhận** (Confirm) to "
        "apply or **Huỷ** (Cancel) to skip.",
    },
    "confirm_delete": {
        "vi": "Mình sẽ **xoá vĩnh viễn** ticket **{key}** trên Jira, không khôi phục được. Bấm "
        "**Xác nhận** để xoá hoặc **Huỷ** để giữ lại.",
        "en": "I will **permanently delete** ticket **{key}** in Jira; this cannot be undone. "
        "Click **Xác nhận** (Confirm) to delete or **Huỷ** (Cancel) to keep it.",
    },
    "updated": {
        "vi": "Đã cập nhật **{key}**: {changes} ({url}).",
        "en": "Updated **{key}**: {changes} ({url}).",
    },
    "deleted": {
        "vi": "Đã xoá ticket **{key}**: {summary}.",
        "en": "Deleted ticket **{key}**: {summary}.",
    },
    "cancelled_change": {
        "vi": "Đã huỷ, ticket {key} không thay đổi.",
        "en": "Cancelled, ticket {key} was not changed.",
    },
    "failed_write": {
        "vi": "Không thực hiện được trên Jira: {error}",
        "en": "Jira refused the change: {error}",
    },
    "need_key": {
        "vi": "Bạn muốn thao tác trên ticket nào? Hãy ghi rõ mã ticket, ví dụ {project}-12.",
        "en": "Which ticket do you mean? Please give its key, e.g. {project}-12.",
    },
    "not_found": {
        "vi": "Không tìm thấy ticket {key} trên Jira (có thể đã bị xoá hoặc bạn không có quyền).",
        "en": "Ticket {key} was not found in Jira (deleted, or no permission).",
    },
    "no_change": {
        "vi": "Bạn muốn thay đổi gì trên {key}? Ví dụ: gán cho tôi, chuyển sang In Progress, "
        "đổi priority sang High, hoặc thêm bình luận.",
        "en": "What should change on {key}? E.g. assign it to me, move it to In Progress, set "
        "priority to High, or add a comment.",
    },
    "user_not_found": {
        "vi": "Không tìm thấy người dùng “{who}” có thể được gán ticket trong project này.",
        "en": "No assignable user matches “{who}” in this project.",
    },
    "no_transition": {
        "vi": "Ticket {key} không chuyển được sang “{wanted}” từ trạng thái hiện tại. Các trạng "
        "thái có thể chuyển: {available}. (Một số workflow chỉ cho người được gán chuyển sang "
        "In Progress: thử “gán {key} cho tôi và chuyển sang {wanted}”.)",
        "en": "Ticket {key} cannot move to “{wanted}” from its current status. Possible: "
        "{available}. (Some workflows only let the assignee start work: try “assign {key} to "
        "me and move it to {wanted}”.)",
    },
    "user_ambiguous": {
        "vi": "Có nhiều người khớp “{who}”: {names}. Bạn ghi rõ họ tên đầy đủ giúp mình.",
        "en": "Several people match “{who}”: {names}. Please give the full name.",
    },
    "partial_status": {
        "vi": "đã áp dụng các thay đổi khác của {key} nhưng workflow không cho chuyển sang "
        "“{wanted}”",
        "en": "the other changes to {key} were applied but the workflow does not allow “{wanted}”",
    },
    "bad_priority": {
        "vi": "Priority “{wanted}” không hợp lệ. Chọn một trong: {available}.",
        "en": "Priority “{wanted}” is not valid. Use one of: {available}.",
    },
    "delete_forbidden": {
        "vi": "Chỉ Quản lý hoặc Admin mới được xoá ticket. Bạn có thể nhờ quản lý xoá {key}, hoặc "
        "chuyển nó sang Done.",
        "en": "Only managers and admins can delete tickets. Ask a manager to delete {key}, or "
        "move it to Done.",
    },
    "jira_no_delete": {
        "vi": "Tài khoản Jira của DevMate không có quyền xoá ticket {key} (Delete issues). "
        "Nhờ admin project thêm tài khoản này vào vai trò Administrators, hoặc chuyển "
        "ticket sang Done.",
        "en": "DevMate's Jira account lacks the Delete issues permission for {key}. Ask a project "
        "admin to add it to the Administrators role, or move the ticket to Done.",
    },
    "list_title": {
        "vi": "Ticket project {project} ({count} kết quả, mới cập nhật trước)",
        "en": "Tickets of project {project} ({count} results, most recently updated first)",
    },
    "list_empty": {
        "vi": "Không có ticket nào của project {project} khớp yêu cầu.",
        "en": "No ticket of project {project} matches.",
    },
    "report_failed": {
        "vi": "Không đọc được Jira: {error}",
        "en": "Could not read Jira: {error}",
    },
}


@dataclass(frozen=True)
class RouterPrompt:
    """A router system prompt together with the version it came from.

    Attributes:
        text: The system prompt.
        version: Version label, e.g. ``local-v1`` or ``langfuse-v3``.
    """

    text: str
    version: str


def read_local_router_prompt(version: str = "v1") -> RouterPrompt:
    """Read ``prompts/router_<version>.txt``.

    Args:
        version: Local version label such as ``v1`` or ``v2``.

    Returns:
        The prompt; falls back to v1 when the requested file does not exist.
    """
    path = PROMPTS_DIR / f"router_{version}.txt"
    if not path.exists():
        logger.warning("Router prompt %s not found, falling back to v1", path.name)
        version, path = "v1", PROMPTS_DIR / "router_v1.txt"
    return RouterPrompt(text=path.read_text(encoding="utf-8").strip(), version=f"local-{version}")


@lru_cache(maxsize=1)
def _langfuse_client():  # noqa: ANN202 - optional dependency, type depends on install
    """Create one Langfuse client for prompt management, or None if not configured."""
    settings = get_settings()
    if not settings.langfuse_enabled:
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def load_router_prompt() -> RouterPrompt:
    """Return the router prompt currently in production.

    Langfuse is tried first when ``PROMPT_SOURCE=langfuse``; any error (server down, prompt
    not created yet) falls back to the local file so the chat keeps working (NFR-03).
    """
    settings = get_settings()
    local = read_local_router_prompt(settings.router_prompt_version)
    if settings.prompt_source != "langfuse":
        return local
    client = _langfuse_client()
    if client is None:
        return local
    try:
        prompt = client.get_prompt(
            settings.router_prompt_name,
            label="production",
            cache_ttl_seconds=60,
            fallback=local.text,
            # SDK v2 passes this to backoff's max_tries, which counts the first call: 0 never
            # matches and retries forever when Langfuse is down or the prompt is missing.
            # 1 = one call, no retry, then the local fallback.
            max_retries=1,
            fetch_timeout_seconds=3,
        )
    except Exception as exc:  # noqa: BLE001 - observability must never break the chat
        logger.warning("Langfuse prompt fetch failed (%s); using %s", exc, local.version)
        return local
    if getattr(prompt, "is_fallback", False):
        return local
    return RouterPrompt(text=prompt.compile(), version=f"langfuse-v{prompt.version}")
