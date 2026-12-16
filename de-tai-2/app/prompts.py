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
Keep answers concise; use Markdown code blocks for code."""

RAG_SYSTEM_PROMPT = """You are DevMate, the internal knowledge assistant of Tekora Software.
Answer ONLY using the provided retrieved context below. Do not use outside knowledge and do not
guess. If the context does not contain the answer, say that the handbook has no information about
it.
Cite the section IDs you used in square brackets right after the facts they support, for example
"The per diem is $150 per day [SEC-01]."
Always reply in the same language as the user's question (Vietnamese or English).

Retrieved context:
{context}"""

GRADER_SYSTEM_PROMPT = """You grade whether a retrieved document chunk is relevant to a user
question about Tekora's internal handbook. Answer relevant=true if the chunk contains
information that helps answer the question, even partially. Answer relevant=false if it is about
a different topic. The question may be in Vietnamese and the chunk in English."""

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

ACTION_SYSTEM_PROMPT = """You are the Action Agent of DevMate at Tekora Software. Turn the user's
request into one Jira action:
- tool="create_ticket" when they ask to create / open / log a ticket, task or bug;
- tool="estimate_effort" when they ask how long some work takes or how many story points;
- tool="weekly_report" when they ask for the weekly / status report of the team.
summary: a short imperative ticket title (max 12 words) in the user's language, or the work being
estimated. description: 2-5 lines with context and acceptance criteria as "- " bullet points.
issue_type: "Bug" for defects, "Story" for user-facing features, otherwise "Task".
estimate_days: realistic effort in engineer-days (0.5 to 30) for one mid-level engineer, including
tests and code review. story_points: the closest Fibonacci value (1, 2, 3, 5, 8, 13).
rationale: one sentence explaining the estimate, in the user's language.
For weekly_report fill the other fields with short placeholders."""

ACTION_MESSAGES = {
    "confirm": {
        "vi": "Mình sẽ tạo ticket Jira dưới đây trong project {project}. Bấm **Xác nhận** để tạo "
        "hoặc **Huỷ** để bỏ qua.",
        "en": "I will create the following Jira ticket in project {project}. Click **Confirm** "
        "to create it or **Cancel** to skip.",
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
