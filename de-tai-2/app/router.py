"""Semantic router with confidence (FR-02, FR-12) and a keyword baseline (experiment E1).

Owner: Bảo (B2).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.prompts import RouterPrompt, load_router_prompt

Route = Literal["rag", "general", "action"]


class RouteDecision(BaseModel):
    """Structured output of the router.

    Attributes:
        route: ``rag`` for internal knowledge (handbook, documents, Confluence, Jira status),
            ``action`` for requests to do something in Jira (create a ticket, estimate effort,
            weekly report), ``general`` for everything else.
        confidence: How sure the router is, from 0 to 1.
        reason: One short sentence explaining the decision.
    """

    route: Route = Field(
        description="'rag' for Tekora internal knowledge questions, 'action' to create a Jira "
        "ticket / estimate effort / write the weekly report, else 'general'"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence from 0 to 1")
    reason: str = Field(description="One short sentence explaining the decision")


_VI_CHARS = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]")
# Vietnamese typed without accents: one phrase that cannot be English is enough, while words that
# are also English or names ("ban", "Minh") only count when two of them appear.
_VI_PHRASES = re.compile(
    r"\b(khong|chinh sach|quy trinh|quy dinh|cong ty|cong tac|nghi phep|bao nhieu|bao lau|la gi|"
    r"the nao|lam sao|may ngay|xin chao|cua toi|cua minh|cho toi|cho minh|giup)\b"
)
_VI_HINTS = re.compile(r"\b(ban|minh|toi|cho|cua|nay|voi|duoc|cac|nhung)\b")


def detect_language(text: str) -> str:
    """Return ``vi`` for Vietnamese text, otherwise ``en``.

    Args:
        text: User message.

    Returns:
        ``vi`` or ``en``.
    """
    lowered = text.lower()
    if _VI_CHARS.search(lowered) or _VI_PHRASES.search(lowered):
        return "vi"
    return "vi" if len(set(_VI_HINTS.findall(lowered))) >= 2 else "en"


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


# Keyword baseline. Matched against the accent-free lower-case query.
_RAG_KEYWORDS = (
    "tekora",
    "company",
    "our ",
    "we have",
    "do we",
    "policy",
    "policies",
    "handbook",
    "travel",
    "trip",
    "per diem",
    "hotel",
    "lodging",
    "accommodation",
    "expense",
    "reimburs",
    "remote",
    "hybrid",
    "onsite",
    "work from home",
    "wfh",
    "laptop",
    "macbook",
    "equipment",
    "leave",
    "vacation",
    "holiday",
    "sick day",
    "parental",
    "maternity",
    "paternity",
    "sprint",
    "definition of done",
    "dod",
    "definition of ready",
    "code review",
    "pull request approval",
    "incident",
    "on-call",
    "oncall",
    "p1",
    "p2",
    "postmortem",
    "onboarding",
    "buddy",
    "probation",
    "salary",
    "salary band",
    "bonus",
    "promotion",
    "pip",
    "performance review",
    "headcount",
    "hiring",
    "stipend",
    "convention",
    "naming rule",
    "chinh sach",
    "quy dinh",
    "quy trinh",
    "cong ty",
    "cong tac",
    "khach san",
    "luu tru",
    "nghi phep",
    "lam tu xa",
    "thiet bi",
    "luong",
    "su co",
    "tuyen dung",
    "phu cap",
    "danh gia",
    "thu viec",
    "hoan tien",
    "jira",
    "ticket",
    "confluence",
    "deploy",
    "rollback",
    "release",
    "runbook",
    "freeze",
    "api guideline",
    "learning budget",
    "benefit",
    "budget",
    "trien khai",
    "phuc loi",
    "ngan sach",
    "hoc tap",
    "bao hiem",
    "kham suc khoe",
    "sinh nhat",
    "team building",
    "production",
    "moi truong phat trien",
)
# Requests to act in Jira (Action Agent, FR-17). Checked before the RAG keywords.
_ACTION_KEYWORDS = (
    "create a ticket",
    "create ticket",
    "create a jira",
    "create an issue",
    "open a ticket",
    "file a bug",
    "log a bug",
    "raise a ticket",
    "make a ticket",
    "tao ticket",
    "tao mot ticket",
    "tao task",
    "tao issue",
    "tao bug",
    "mo ticket",
    "estimate",
    "story point",
    "how long will it take",
    "uoc luong",
    "mat bao lau",
    "weekly report",
    "status report",
    "report for this week",
    "bao cao tuan",
    "tong hop tuan",
    # changes to existing tickets
    "assign",
    "gan ticket",
    "gan bug",
    "gan task",
    "giao ticket",
    "giao bug",
    "giao task",
    "xoa ticket",
    "xoa bug",
    "xoa task",
    "delete ticket",
    "delete the ticket",
    "delete this ticket",
    "remove the ticket",
    "close ticket",
    "close the ticket",
    "dong ticket",
    "dong bug",
    "move ticket",
    "chuyen ticket",
    "chuyen bug",
    "chuyen trang thai",
    "doi trang thai",
    "doi priority",
    "set priority",
    "add a comment",
    "them comment",
    "them binh luan",
    # listing tickets
    "my tickets",
    "my bugs",
    "ticket cua toi",
    "bug cua toi",
    "task cua toi",
    "danh sach ticket",
    "liet ke ticket",
    "liet ke bug",
    "liet ke cac ticket",
    "liet ke cac bug",
    "liet ke cac task",
    "bug dang mo",
    "ticket dang mo",
    "task dang mo",
    "list tickets",
    "list bugs",
)
# "gán DEV-12 cho An", "xoá DEV-12", "move DEV-12 to Done": a verb followed by a ticket key
_ACTION_ON_KEY_RE = re.compile(
    r"\b(gan|giao|assign|xoa|delete|remove|dong|close|reopen|mo lai|chuyen|move|comment|"
    r"binh luan)\b[^.?!]{0,25}\b[a-z][a-z0-9]+-\d+\b"
)
_ISSUE_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b")  # Jira key such as DEV-101
_GENERAL_HINTS = (
    "xin chao",
    "chao ban",
    "hello",
    "hi ",
    "hey",
    "thank",
    "cam on",
    "explain",
    "giai thich",
    "what is the difference",
    "khac nhau",
    "how do i write",
    "viet ham",
    "python",
    "javascript",
    "sql",
    "algorithm",
    "thuat toan",
    "big o",
    "regex",
    "docker",
    "git ",
    "calculate",
    "tinh ",
)


def keyword_classify(query: str) -> RouteDecision:
    """Classify a query with keyword rules only (no LLM). Used as the E1 baseline.

    Args:
        query: User message.

    Returns:
        A RouteDecision; confidence reflects how many keywords matched.
    """
    text = f" {_strip_accents(query)} "
    action_hits = [k for k in _ACTION_KEYWORDS if k in text]
    action_hits += [m.group(1) for m in _ACTION_ON_KEY_RE.finditer(text)]
    if action_hits:
        confidence = min(0.95, 0.75 + 0.1 * len(action_hits))
        return RouteDecision(
            route="action", confidence=confidence, reason=f"keywords: {action_hits[:3]}"
        )
    rag_hits = [k for k in _RAG_KEYWORDS if k in text] + _ISSUE_KEY_RE.findall(query)
    general_hits = [k for k in _GENERAL_HINTS if k in text]
    if rag_hits and len(rag_hits) >= len(general_hits):
        confidence = min(0.95, 0.65 + 0.1 * len(rag_hits))
        return RouteDecision(route="rag", confidence=confidence, reason=f"keywords: {rag_hits[:3]}")
    if general_hits:
        confidence = min(0.95, 0.7 + 0.1 * len(general_hits))
        return RouteDecision(
            route="general", confidence=confidence, reason=f"keywords: {general_hits[:3]}"
        )
    return RouteDecision(route="general", confidence=0.55, reason="no keyword matched")


def _history_text(history: Sequence[BaseMessage], max_messages: int = 6) -> str:
    lines = []
    for message in list(history)[-max_messages:]:
        role = "User" if message.type == "human" else "Assistant"
        content = message.content if isinstance(message.content, str) else str(message.content)
        lines.append(f"{role}: {content[:300]}")
    return "\n".join(lines)


def build_router_messages(
    query: str, history: Sequence[BaseMessage] | None, prompt: RouterPrompt
) -> list[BaseMessage]:
    """Build the messages sent to the router LLM.

    Args:
        query: Latest user message.
        history: Previous messages of the conversation (may be empty).
        prompt: Router system prompt.

    Returns:
        A system message and one human message.
    """
    history_block = _history_text(history or [])
    content = f"Conversation so far:\n{history_block}\n\n" if history_block else ""
    content += f"Latest user message:\n{query}"
    return [SystemMessage(content=prompt.text), HumanMessage(content=content)]


def classify(
    query: str,
    history: Sequence[BaseMessage] | None = None,
    llm: BaseChatModel | None = None,
    prompt: RouterPrompt | None = None,
    config: RunnableConfig | None = None,
) -> RouteDecision:
    """Classify a query with the LLM router using structured output.

    Args:
        query: Latest user message.
        history: Previous messages, used for short follow-ups.
        llm: Chat model; defaults to the configured model.
        prompt: Router prompt; defaults to the production prompt (Langfuse or local file).
        config: LangChain run config (callbacks, tags) so the call appears in the trace.

    Returns:
        The route, confidence and reason.
    """
    from app.llm import get_chat_model  # local import avoids a cycle with fake_llm

    model = llm or get_chat_model()
    router_prompt = prompt or load_router_prompt()
    structured = model.with_structured_output(RouteDecision)
    run_config: RunnableConfig = {**(config or {}), "run_name": "route_decision"}
    result = structured.invoke(build_router_messages(query, history, router_prompt), run_config)
    if isinstance(result, dict):
        result = RouteDecision(**result)
    return result
