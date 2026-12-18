"""Deterministic offline chat model used when there is no OpenAI key, and in tests.

Owner: Bảo. It supports everything the graph needs from a real model:

* ``with_structured_output(RouteDecision)`` -> keyword router,
* ``with_structured_output(GradeDecision)`` -> word-overlap relevance grader,
* plain calls for the rewrite, RAG and general prompts, with token streaming.

Behaviour can be overridden per test with ``route_fn``, ``grade_fn`` and ``rewrite_fn``.
The answers are obviously canned; the model exists so the whole pipeline (graph, AG-UI
server, Gradio, Langfuse spans) can run and be tested offline.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ConfigDict

from app.prompts import CONTEXTUALIZE_SYSTEM_PROMPT, GRADER_SYSTEM_PROMPT, REWRITE_SYSTEM_PROMPT
from app.router import RouteDecision, detect_language, keyword_classify

_STOP = frozenset(
    "a an the of to in on for and or is are be what how do does i my we our at with can could "
    "should when where which who about tekora policy policies company have has any there this "
    "that it me you your much many get need".split()
    # Vietnamese function words (accent-free), so "bao nhiêu" / "là gì" do not count as overlap
    + "la gi bao nhieu nao nhung cua cho duoc khong mot cac va voi thi neu nay vay "
    "minh ban toi chung hay nhu the".split()
)

_VI_TO_EN = {
    "khach san": "hotel lodging business travel",
    "luu tru": "lodging hotel business travel",
    "cong tac": "business travel per diem",
    "cong tac phi": "business travel per diem expenses",
    "lam tu xa": "remote hybrid work",
    "nghi phep": "annual leave time off",
    "thiet bi": "equipment laptop",
    "may tinh": "laptop equipment",
    "su co": "incident severity runbook",
    "luong": "salary bands compensation",
}


def _words(text: str) -> set[str]:
    """Content words of ``text``, accent-free so Vietnamese syllables match too."""
    plain = _strip_accents(text)
    words = {w for w in re.findall(r"[a-z0-9$]+", plain) if w not in _STOP and len(w) > 2}
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words}


def _strip_accents(text: str) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def default_grade(question: str, document: str) -> bool:
    """Return True when at least half of the question's content words occur in the document.

    The check runs on all words and, separately, on the words typed without accents
    (mostly the English keywords the rewrite step adds), so a Vietnamese question still
    matches an English handbook section and a Vietnamese Confluence page alike.
    """
    doc_words = _words(document)
    ascii_part = " ".join(t for t in question.split() if t.isascii())
    for q_words in (_words(question), _words(ascii_part)):
        if q_words and len(q_words & doc_words) >= max(1, (len(q_words) + 1) // 2):
            return True
    return False


_FOLLOW_UP = (
    "do",
    "that",
    "it",
    "no",
    "vay",
    "thi sao",
    "y toi la",
    "con ",
    "the con",
    "what about",
)


def default_contextualize(prompt: str) -> str:
    """Offline follow-up resolution: short or referring messages get the last user question."""
    conversation, _, latest = prompt.partition("\n\nLatest message:\n")
    users = [
        line.removeprefix("User: ")
        for line in conversation.splitlines()
        if line.startswith("User: ")
    ]
    plain = f" {_strip_accents(latest)} "
    refers = any(f" {w} " in plain or f" {w}" in plain for w in _FOLLOW_UP)
    if users and (refers or len(latest.split()) <= 4):
        return f"{users[-1]} {latest}".strip()
    return latest.strip()


def default_rewrite(question: str) -> str:
    """Translate common Vietnamese policy words to English keywords."""
    plain = _strip_accents(question)
    extra = [en for vi, en in _VI_TO_EN.items() if vi in plain]
    return f"{question} {' '.join(extra)}".strip() if extra else f"{question} handbook rules"


def default_judge(human: str) -> dict[str, Any]:
    """Score = share of answer words found in the context (or in the question)."""
    answer = human.rsplit("ANSWER:\n", 1)[-1]
    reference = human.rsplit("ANSWER:\n", 1)[0]
    a_words = _words(re.sub(r"\[[A-Z]+-\d+\]", "", answer))
    if not a_words:
        return {"score": 0.0, "reason": "empty answer"}
    score = round(len(a_words & _words(reference)) / len(a_words), 2)
    return {"score": score, "reason": "word overlap with the reference (offline judge)"}


_ACTION_PREFIX_RE = re.compile(
    r"^\s*(please\s+)?(create|open|log|file|raise|make)\s+(a\s+|an\s+)?(jira\s+)?"
    r"(ticket|task|bug|issue)\s*(to|for|:)?\s*|^\s*(hãy\s+)?(tạo|mở)\s+(một\s+)?"
    r"(ticket|task|issue|bug)\s*(để|cho|:)?\s*|^\s*(estimate|ước lượng)\s+(the\s+)?"
    r"(effort\s+)?(to|for|cho)?\s*(việc\s+)?",
    re.IGNORECASE,
)


_KEY_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]+-\d+)\b")
_ME = ("cho toi", "cho minh", "to me", "chinh toi", "myself", "cua toi", "cua minh", "my ")
_NAME_RE = re.compile(r"\b(?:cho|to)\s+((?:[A-ZĐ][\w]+\s?){1,3})")
_COMMENT_RE = re.compile(r"(?:comment|bình luận|ghi chú)[^:]*:\s*(.+)$", re.IGNORECASE)


def _offline_status(plain: str) -> str:
    """Target status named in an accent-free request, or ''."""
    if any(k in plain for k in ("in progress", "dang lam", "dang xu ly")):
        return "In Progress"
    if any(k in plain for k in ("done", "xong", "hoan thanh", "dong ", "close", "resolve")):
        return "Done"
    if any(k in plain for k in ("to do", "todo", "mo lai", "reopen")):
        return "To Do"
    if any(k in plain for k in ("dang mo", "open")):
        return "Open"  # the word the real model uses, too
    return ""


def default_action_plan(query: str) -> dict[str, Any]:
    """Keyword planner of the Action Agent: tool, ticket key, changes and an estimate."""
    plain = _strip_accents(query)
    key_match = _KEY_RE.search(query)
    issue_key = key_match.group(1).upper() if key_match else ""
    ticket_word = issue_key or any(w in plain for w in ("ticket", "bug", "task", "issue"))
    if any(k in plain for k in ("estimate", "uoc luong", "story point", "mat bao lau", "how long")):
        tool = "estimate_effort"
    elif any(k in plain for k in ("report", "bao cao", "tong hop tuan")):
        tool = "weekly_report"
    elif ticket_word and any(k in plain for k in ("xoa ", "delete", "remove")):
        tool = "delete_ticket"
    elif any(k in plain for k in ("liet ke", "danh sach", "list ", "my ticket", "my bug")) or (
        ticket_word and any(k in plain for k in ("cua toi", "cua minh", "nao dang"))
    ):
        tool = "list_tickets"
    elif any(
        k in plain
        for k in (
            "assign",
            "gan ",
            "giao ",
            "chuyen",
            "move",
            "dong ",
            "close",
            "priority",
            "comment",
            "binh luan",
            "reopen",
            "mo lai",
        )
    ) and not any(k in plain for k in ("tao ", "create", "open a", "log a", "file a")):
        tool = "update_ticket"
    else:
        tool = "create_ticket"

    assignee = ""
    if any(k in plain for k in ("unassign", "bo gan", "go assign")):
        assignee = "unassigned"
    elif any(k in plain for k in _ME):
        assignee = "me"
    elif tool in ("update_ticket", "list_tickets") and (name := _NAME_RE.search(query)):
        assignee = name.group(1).strip()
    priority = next(
        (p for p in ("Highest", "High", "Medium", "Lowest", "Low") if p.lower() in plain), ""
    )
    comment = _COMMENT_RE.search(query)

    summary = _ACTION_PREFIX_RE.sub("", query).strip(" .:") or query.strip()
    summary = summary[:1].upper() + summary[1:]
    bug = any(k in plain for k in ("bug", "loi", "crash", "fix", "sua", "broken", "error"))
    words = len(re.findall(r"\w+", summary))
    days = float(min(13, max(1, words // 3)))
    points = next(p for p in (1, 2, 3, 5, 8, 13) if p >= days)
    list_type = "Bug" if "bug" in plain else ""
    return {
        "tool": tool,
        "issue_key": issue_key,
        "summary": summary[:120],
        "description": f"Requested via DevMate: {query.strip()}\n"
        "- Acceptance criteria: the change is implemented, tested and reviewed",
        "issue_type": list_type if tool == "list_tickets" else ("Bug" if bug else "Task"),
        "assignee": assignee if tool in ("update_ticket", "list_tickets") else "",
        "status": _offline_status(plain) if tool in ("update_ticket", "list_tickets") else "",
        "priority": priority if tool == "update_ticket" else "",
        "comment": comment.group(1).strip() if comment and tool == "update_ticket" else "",
        "estimate_days": days,
        "story_points": points,
        "rationale": "Offline estimate based on the size of the request.",
    }


class GradeDecision(BaseModel):
    """Mirror of the grader schema; the real one lives in :mod:`app.graph`."""

    relevant: bool


def _text(message: BaseMessage) -> str:
    return message.content if isinstance(message.content, str) else str(message.content)


class FakeChatModel(BaseChatModel):
    """Offline stand-in for ChatOpenAI.

    Attributes:
        route_fn: Optional override of the router.
        grade_fn: Optional override of the relevance grader ``(question, document) -> bool``.
        rewrite_fn: Optional override of the query rewriter.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    route_fn: Callable[[str], RouteDecision] | None = None
    grade_fn: Callable[[str, str], bool] | None = None
    rewrite_fn: Callable[[str], str] | None = None

    @property
    def _llm_type(self) -> str:
        return "devmate-fake"

    # ----------------------------------------------------------------- structured output
    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:  # noqa: ARG002
        """Return a runnable that produces ``schema`` instances without any network call."""
        fields = getattr(schema, "model_fields", {})

        def _run(messages: list[BaseMessage]) -> Any:
            human = _text(messages[-1])
            if "tool" in fields:
                return schema(**default_action_plan(human))
            if "route" in fields:
                query = human.split("Latest user message:\n", 1)[-1].strip()
                decision = (self.route_fn or keyword_classify)(query)
                return schema(**decision.model_dump())
            if "relevant" in fields:
                question, _, document = human.partition("\n\nDocument:\n")
                question = question.removeprefix("Question:\n")
                return schema(relevant=(self.grade_fn or default_grade)(question, document))
            if "score" in fields:
                return schema(**default_judge(human))
            raise ValueError(f"FakeChatModel does not support schema {schema!r}")

        return RunnableLambda(_run, name=f"fake_structured_{getattr(schema, '__name__', 'out')}")

    # ----------------------------------------------------------------- free text
    def _answer(self, messages: list[BaseMessage]) -> str:
        system = _text(messages[0]) if messages and messages[0].type == "system" else ""
        question = _text(messages[-1])
        if system.startswith(CONTEXTUALIZE_SYSTEM_PROMPT[:40]):
            return default_contextualize(question)
        if system.startswith(REWRITE_SYSTEM_PROMPT[:40]):
            return (self.rewrite_fn or default_rewrite)(question)
        if system.startswith(GRADER_SYSTEM_PROMPT[:40]):
            return "yes"
        if "Retrieved context:" in system:
            return self._rag_answer(question, system.split("Retrieved context:", 1)[1])
        return self._general_answer(question, len(messages) - 2)

    @staticmethod
    def _rag_answer(question: str, context: str) -> str:
        q_words = _words(question)
        scored: list[tuple[int, str, str]] = []
        for chunk in context.split("\n\n---\n\n"):
            match = re.match(r"\s*\[(?P<id>[A-Z]+-\d+)\][^\n]*\n(?P<body>.*)", chunk, re.S)
            if not match:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", match.group("body")):
                score = len(q_words & _words(sentence))
                if score:
                    scored.append((score, sentence.strip(), match.group("id")))
        if not scored:
            return "The handbook has no information about this."
        scored.sort(key=lambda item: -item[0])
        return " ".join(f"{sentence} [{sec}]" for _, sentence, sec in scored[:2])

    @staticmethod
    def _general_answer(question: str, history_len: int) -> str:
        lang = detect_language(question)
        plain = _strip_accents(question)
        if any(g in plain for g in ("xin chao", "chao ban", "hello", "hi", "hey")):
            if lang == "vi":
                return "Xin chào! Mình là DevMate, trợ lý tri thức nội bộ của Tekora. Bạn cần gì?"
            return "Hello! I am DevMate, Tekora's internal knowledge assistant. How can I help?"
        memory = f" (I remember {history_len} earlier messages.)" if history_len > 0 else ""
        if lang == "vi":
            return f'[Chế độ offline] Mình sẽ trả lời câu: "{question}" khi có API key.{memory}'
        return f'[Offline mode] I would answer "{question}" with a real LLM.{memory}'

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Return the canned answer in one piece."""
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self._answer(messages)))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream the canned answer word by word, like a real model."""
        for token in re.findall(r"\S+\s*", self._answer(messages)):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            yield chunk
