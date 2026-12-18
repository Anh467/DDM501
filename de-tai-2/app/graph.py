r"""LangGraph multi-agent workflow: router -> General | Corrective RAG | Action Agent -> END.

Owner: Bảo (B2-B5). Implements FR-02 to FR-05 and FR-11 to FR-13.

Graph::

    START -> router --(conditional edge)--> general_agent ----------------------------> END
                    |                   \\-> clarify (confidence < threshold) -------> END
                    |-> retrieve -> grade_documents --relevant--> rag_agent ---------> END
                    |        ^                 |  none relevant and retries left
                    |        |                 v
                    |        \\---------- rewrite_query   (at most MAX_REWRITES times)
                    \\-> plan_action --create_ticket--> approve_action (interrupt) --> run_action
                               \\--estimate_effort / weekly_report--------------> run_action -> END

* Action Agent (FR-17, FR-18): ``plan_action`` turns the request into a structured plan; creating
  a ticket pauses at ``approve_action`` with LangGraph ``interrupt()`` until the user confirms or
  cancels (``Command(resume={"approved": ...})``); a cancelled plan creates nothing.

* State is a ``TypedDict`` with ``messages, query, context, route, response`` (C4) plus the
  fields needed by the extensions.
* The graph is compiled with ``MemorySaver`` and keyed by ``thread_id = session_id`` (C6, FR-05).
* Every node passes its ``config`` down to the LLM, so Langfuse shows each node as a nested
  span (C12) without this module importing the observability code.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app import database
from app.atlassian import AtlassianError, get_atlassian, list_filter, pick_transition
from app.config import get_settings
from app.llm import get_chat_model
from app.prompts import (
    ACTION_MESSAGES,
    ACTION_SYSTEM_PROMPT,
    CLARIFY_MESSAGES,
    CONTEXTUALIZE_SYSTEM_PROMPT,
    GENERAL_SYSTEM_PROMPT,
    GRADER_SYSTEM_PROMPT,
    LANGUAGE_NAMES,
    NO_INFO_MESSAGES,
    RAG_SYSTEM_PROMPT,
    REWRITE_SYSTEM_PROMPT,
    SOURCES_LABEL,
    RouterPrompt,
    load_router_prompt,
)
from app.router import RouteDecision, detect_language
from app.router import classify as _classify

Retriever = Callable[[str, int, str], list[Document]]

ROUTE_LABELS = {
    "general": "[Routed via General Agent]",
    "rag": "[Routed via RAG Agent]",
    "action": "[Routed via Action Agent]",
}
HISTORY_WINDOW = 10  # messages of history given to the general agent
_CITATION_RE = re.compile(rf"\[({database.SECTION_ID_PATTERN})\]")


class GraphState(TypedDict, total=False):
    """Shared state of the graph.

    Attributes:
        messages: Conversation history, persisted per thread by MemorySaver.
        query: Latest user question.
        context: Retrieved context given to the RAG agent.
        route: ``rag`` or ``general``.
        response: Final answer of this turn.
        confidence: Router confidence (0-1).
        reason: Router explanation.
        needs_clarification: True when confidence is below the threshold.
        prompt_version: Version of the router prompt used.
        role: Role of the user, used to filter documents.
        search_query: Query sent to the vector store (rewritten by Corrective RAG).
        standalone_query: The question made self-contained using the conversation
            ("ý tôi là quy trình đó" -> "quy trình code review là gì?").
        documents: Chunks returned by the last retrieval.
        relevant_documents: Chunks graded as relevant.
        retry_count: Number of query rewrites done in this turn.
        sources: Section IDs cited in the RAG answer.
        action_plan: Structured plan of the Action Agent (tool, summary, estimate...).
        action: Outcome of the action: ``tool``, ``status`` and e.g. the created ticket key.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    context: str
    route: str
    response: str
    confidence: float
    reason: str
    needs_clarification: bool
    prompt_version: str
    role: str
    search_query: str
    standalone_query: str
    documents: list[dict[str, Any]]
    relevant_documents: list[dict[str, Any]]
    retry_count: int
    sources: list[str]
    action_plan: dict[str, Any]
    action: dict[str, Any]


class GradeDecision(BaseModel):
    """Structured output of the relevance grader."""

    relevant: bool = Field(description="True if the chunk helps answer the question")


ActionTool = Literal[
    "create_ticket",
    "update_ticket",
    "delete_ticket",
    "list_tickets",
    "estimate_effort",
    "weekly_report",
]
WRITE_TOOLS = ("create_ticket", "update_ticket", "delete_ticket")
DELETE_ROLES = ("manager", "admin")
PRIORITIES = ("Highest", "High", "Medium", "Low", "Lowest")


class ActionPlan(BaseModel):
    """Structured output of the Action Agent planner."""

    tool: ActionTool = Field(description="Jira action requested by the user")
    issue_key: str = Field(
        default="",
        description="Key of the existing ticket to update or delete, e.g. DEV-101; empty when "
        "the user says 'this ticket' / 'the bug I just created' without a key",
    )
    summary: str = Field(default="", description="Short ticket title, or the work estimated")
    description: str = Field(default="", description="Context and acceptance criteria, 2-5 lines")
    issue_type: Literal["Task", "Bug", "Story", ""] = Field(
        default="Task", description="Issue type of a new ticket, or a list filter ('' = any)"
    )
    assignee: str = Field(
        default="",
        description="'me' for the user, a person's name, 'unassigned' to clear, '' = no change",
    )
    status: str = Field(default="", description="Target status (update) or status filter (list)")
    priority: str = Field(default="", description="Highest, High, Medium, Low or Lowest; '' = keep")
    comment: str = Field(default="", description="Comment to add to the ticket, '' = none")
    estimate_days: float = Field(default=1, ge=0.5, le=30, description="Effort in engineer-days")
    story_points: int = Field(default=1, ge=1, le=13, description="Closest Fibonacci points")
    rationale: str = Field(default="", description="One sentence explaining the estimate")


def route_label(route: str) -> str:
    """Return the label shown under every answer in the UI (C7)."""
    return ROUTE_LABELS.get(route, ROUTE_LABELS["general"])


def classify(query: str, history: list[AnyMessage] | None = None) -> RouteDecision:
    """Classify one query with the production router (public contract for eval and tests)."""
    return _classify(query, history=history)


logger = logging.getLogger(__name__)

_ISSUE_KEY_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]+-\d+)\b")
MAX_LIVE_ISSUES = 3


def issue_keys(query: str, project_key: str) -> list[str]:
    """Jira keys of ``project_key`` named in ``query`` (case-insensitive), first 3, no repeats."""
    prefix = f"{project_key.upper()}-"
    keys: list[str] = []
    for match in _ISSUE_KEY_RE.findall(query):
        key = match.upper()
        if key.startswith(prefix) and key not in keys:
            keys.append(key)
    return keys[:MAX_LIVE_ISSUES]


def live_issue_docs(client: Any, query: str) -> list[dict[str, Any]]:
    """Fetch the Jira issues named in ``query`` right now, as context documents.

    The knowledge base is a snapshot taken at the last sync; asking about a ticket by key
    must show its current status. Any failure (site down, token revoked) returns an empty
    list so the indexed copy is used instead.
    """
    keys = issue_keys(query, get_settings().jira_project_key)
    if not keys:
        return []
    try:
        issues = client.get_issues(keys)
    except Exception as exc:  # noqa: BLE001 - live lookup must never break the answer
        logger.warning("Live Jira lookup of %s failed: %s", keys, exc)
        return []
    docs = []
    for doc in database.jira_sections(issues):
        meta = doc.metadata
        meta.update(source=database.SOURCE_JIRA, live=True)
        # same header as an indexed chunk, so citations work the same way
        doc.page_content = f"[{meta['section_id']}] {meta['title']} (live)\n{doc.page_content}"
        docs.append(_doc_to_dict(doc) | {"live": True})
    return docs


def recent_conversation(history: list[AnyMessage], turns: int = 6) -> str:
    """The last messages as plain text, so the planner understands "this ticket"."""
    lines = []
    for message in history[-turns:]:
        who = "User" if message.type == "human" else "DevMate"
        text = message.content if isinstance(message.content, str) else str(message.content)
        lines.append(f"{who}: {text[:400]}")
    return "\n".join(lines) or "(none)"


def resolve_issue_key(planned: str, query: str, history: list[AnyMessage], project_key: str) -> str:
    """Which ticket the user means.

    A key typed in the question wins; "this bug" / "the ticket you just created" means the
    latest key of the project in the conversation; the model's guess is used last.
    """
    in_query = issue_keys(query, project_key)
    if in_query:
        return in_query[0]
    for message in reversed(history):
        text = message.content if isinstance(message.content, str) else str(message.content)
        keys = issue_keys(text, project_key)
        if keys:
            return keys[-1]
    planned_keys = issue_keys(planned or "", project_key)
    return planned_keys[0] if planned_keys else ""


def _resolve_user(client: Any, who: str) -> tuple[str, str] | dict[str, Any]:
    """``(account_id, name)`` for ``me`` / a name / ``unassigned``, else an error for the plan."""
    if who.strip().lower() == "unassigned":
        return "", "Unassigned"
    user = client.find_user(who)
    if not user:
        return {"error_key": "user_not_found", "who": who}
    if "candidates" in user:
        return {"error_key": "user_ambiguous", "who": who, "names": ", ".join(user["candidates"])}
    return user["account_id"], user["name"]


def prepare_action(
    client: Any, plan: dict[str, Any], query: str, history: list[AnyMessage], role: str
) -> dict[str, Any]:
    """Check a plan against Jira before asking for approval.

    Resolves the ticket key, the assignee's account, the workflow transition and the
    priority, and lists the changes shown on the approval card. Problems are returned as
    ``error_key`` (a key of ``ACTION_MESSAGES``) plus the values its message needs.
    """
    tool = plan.get("tool")
    project = get_settings().jira_project_key
    who = (plan.get("assignee") or "").strip()
    if tool == "list_tickets":
        resolved: dict[str, Any] = {}
        if who:
            user = _resolve_user(client, who)
            if isinstance(user, dict):
                return {**plan, **user}
            resolved["assignee_id"] = user[0] or "unassigned"
        if plan.get("status"):
            resolved["status_category"] = list_filter(plan["status"])
        return {**plan, "resolved": resolved}
    if tool not in ("update_ticket", "delete_ticket"):
        return plan

    key = resolve_issue_key(plan.get("issue_key", ""), query, history, project)
    if not key:
        return {**plan, "error_key": "need_key", "project": project}
    found = client.get_issues([key])
    if not found:
        return {**plan, "issue_key": key, "error_key": "not_found", "key": key}
    issue = found[0]
    target = {
        k: issue.get(k, "")
        for k in ("key", "summary", "status", "assignee", "priority", "issue_type", "url")
    }
    plan = {**plan, "issue_key": key, "target": target}
    if tool == "delete_ticket":
        if role not in DELETE_ROLES:
            return {**plan, "error_key": "delete_forbidden", "key": key}
        if not client.can_delete(key):
            return {**plan, "error_key": "jira_no_delete", "key": key}
        return plan

    changes: list[dict[str, str]] = []
    resolved = {}
    if who:
        user = _resolve_user(client, who)
        if isinstance(user, dict):
            return {**plan, **user}
        resolved["assignee_id"] = user[0]
        changes.append(
            {"label": "Assignee", "before": issue.get("assignee") or "Unassigned", "after": user[1]}
        )
    if plan.get("status"):
        options = client.transitions(key)
        chosen = pick_transition(options, plan["status"])
        if chosen is None and "assignee_id" in resolved:
            # some workflows only let the assignee start work: resolve it after assigning
            resolved["status_wanted"] = plan["status"]
            changes.append(
                {"label": "Status", "before": issue.get("status", ""), "after": plan["status"]}
            )
        elif chosen is None:
            available = ", ".join(sorted({o["to"] for o in options})) or "—"
            return {
                **plan,
                "error_key": "no_transition",
                "key": key,
                "wanted": plan["status"],
                "available": available,
            }
        elif chosen["to"] != issue.get("status"):
            resolved["transition_id"] = chosen["id"]
            changes.append(
                {"label": "Status", "before": issue.get("status", ""), "after": chosen["to"]}
            )
    if plan.get("priority"):
        wanted = plan["priority"].strip().lower()
        priority = next((p for p in PRIORITIES if p.lower() == wanted), None)
        if priority is None:
            return {
                **plan,
                "error_key": "bad_priority",
                "wanted": plan["priority"],
                "available": ", ".join(PRIORITIES),
            }
        resolved["priority"] = priority
        changes.append(
            {"label": "Priority", "before": issue.get("priority", ""), "after": priority}
        )
    if (plan.get("comment") or "").strip():
        resolved["comment"] = plan["comment"].strip()
        changes.append({"label": "Comment", "before": "", "after": resolved["comment"]})
    if not changes:
        return {**plan, "error_key": "no_change", "key": key}
    return {**plan, "resolved": resolved, "changes": changes}


def _merge_docs(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Interleave two result lists (best of each first) and drop duplicate chunks."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pair in zip(first, second, strict=False):
        for doc in pair:
            if doc["content"] not in seen:
                seen.add(doc["content"])
                merged.append(doc)
    for doc in first[len(second) :] + second[len(first) :]:
        if doc["content"] not in seen:
            seen.add(doc["content"])
            merged.append(doc)
    return merged


def _drop_unknown_citations(text: str, available: set[str]) -> str:
    """Remove ``[ID]`` citations that are not among the retrieved chunks (made-up sources)."""
    return re.sub(
        rf"\s?\[({database.SECTION_ID_PATTERN})\]",
        lambda m: m.group(0) if m.group(1) in available else "",
        text,
    )


def _question(state: GraphState) -> str:
    """The question to grade and answer: standalone when it was a follow-up."""
    return state.get("standalone_query") or state["query"]


def _doc_to_dict(doc: Document) -> dict[str, Any]:
    meta = doc.metadata
    return {
        "content": doc.page_content,
        "section_id": meta.get("section_id", ""),
        "title": meta.get("title", ""),
        "access": meta.get("access", ""),
        "source": meta.get("source", ""),
        "url": meta.get("url", ""),
    }


def _format_context(docs: list[dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(doc["content"] for doc in docs)


def _sources_footer(sources: list[str], docs: list[dict[str, Any]], lang: str) -> str:
    titles = {doc["section_id"]: doc["title"] for doc in docs}
    items = ", ".join(f"[{sec}] {titles.get(sec, '')}".strip() for sec in sources)
    return f"\n\n{SOURCES_LABEL[lang]}: {items}"


def build_graph(
    llm: BaseChatModel | None = None,
    retriever: Retriever | None = None,
    checkpointer: Any | None = None,
    router_prompt: RouterPrompt | None = None,
    corrective: bool = True,
    atlassian: Any | None = None,
) -> Any:
    """Build and compile the DevMate graph.

    Args:
        llm: Chat model for every node; defaults to :func:`app.llm.get_chat_model`.
        retriever: ``(query, k, role) -> documents``; defaults to :func:`app.database.retrieve`.
        checkpointer: LangGraph checkpointer; defaults to a new ``MemorySaver``.
        router_prompt: Fixed router prompt (for experiments); defaults to the production one.
        corrective: False builds plain RAG (retrieve -> answer, no grading), for experiment E2.
        atlassian: Jira client for the Action Agent; defaults to
            :func:`app.atlassian.get_atlassian` (real site or JSON simulator), resolved per call.

    Returns:
        The compiled graph.
    """
    settings = get_settings()
    model = llm or get_chat_model()
    search = retriever or (lambda q, k, role: database.retrieve(q, k=k, role=role))

    def router(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Decide the route and its confidence with structured output."""
        prompt = router_prompt or load_router_prompt()
        history = state.get("messages", [])[:-1]
        decision = _classify(state["query"], history, llm=model, prompt=prompt, config=config)
        return {
            "route": decision.route,
            "confidence": round(decision.confidence, 3),
            "reason": decision.reason,
            "needs_clarification": decision.confidence < settings.router_confidence_threshold,
            "prompt_version": prompt.version,
        }

    def general_agent(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Answer general questions using the conversation history."""
        history = state.get("messages", [])[-HISTORY_WINDOW:]
        messages = [SystemMessage(content=GENERAL_SYSTEM_PROMPT), *history]
        answer = model.invoke(messages, config)
        text = answer.content if isinstance(answer.content, str) else str(answer.content)
        return {"response": text, "messages": [AIMessage(content=text)]}

    def clarify(state: GraphState) -> dict[str, Any]:
        """Ask the user to rephrase when the router is not confident."""
        text = CLARIFY_MESSAGES[detect_language(state["query"])]
        return {"response": text, "messages": [AIMessage(content=text)]}

    def standalone(state: GraphState, config: RunnableConfig) -> str:
        """The question with follow-up references resolved from the conversation."""
        history = state.get("messages", [])[:-1]
        if not any(m.type == "human" for m in history):
            return state["query"]
        messages = [
            SystemMessage(content=CONTEXTUALIZE_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Conversation:\n{recent_conversation(history)}\n\n"
                f"Latest message:\n{state['query']}"
            ),
        ]
        answer = model.invoke(messages, {**config, "run_name": "contextualize"})
        text = answer.content if isinstance(answer.content, str) else str(answer.content)
        return text.strip() or state["query"]

    def translate_query(question: str, config: RunnableConfig) -> str:
        """English search query for a Vietnamese question (same prompt as Corrective RAG)."""
        messages = [SystemMessage(content=REWRITE_SYSTEM_PROMPT), HumanMessage(content=question)]
        answer = model.invoke(messages, {**config, "run_name": "translate_query"})
        text = answer.content if isinstance(answer.content, str) else str(answer.content)
        return text.strip() or question

    def retrieve(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Fetch chunks the user's role may read; tickets named by key come live from Jira."""
        update: dict[str, Any] = {}
        question = state.get("standalone_query")
        if not question:
            question = standalone(state, config)
            # later rewrites (Corrective RAG) start from the resolved question
            update = {"standalone_query": question, "search_query": question}
        role = state.get("role", "")
        if state.get("retry_count"):
            query = state.get("search_query") or question
            docs = [_doc_to_dict(d) for d in search(query, settings.retrieval_k, role)]
        else:
            docs = [_doc_to_dict(d) for d in search(question, settings.retrieval_k, role)]
            if detect_language(question) == "vi":
                # Vietnamese wording pulls Vietnamese pages first and hides the English
                # handbook: search the English translation too and merge both lists
                english = translate_query(question, config)
                found = [_doc_to_dict(d) for d in search(english, settings.retrieval_k, role)]
                docs = _merge_docs(docs, found)
        if settings.jira_live_lookup:
            live = live_issue_docs(atlassian or get_atlassian(), f"{state['query']} {question}")
            fresh = {doc["section_id"] for doc in live}
            docs = live + [doc for doc in docs if doc["section_id"] not in fresh]
        return {**update, "documents": docs, "context": _format_context(docs)}

    def grade_documents(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Keep only chunks the LLM grades as relevant to the original question."""
        docs = state.get("documents", [])
        if not docs:
            return {"relevant_documents": []}
        grader = model.with_structured_output(GradeDecision)
        batches = [
            [
                SystemMessage(content=GRADER_SYSTEM_PROMPT),
                HumanMessage(content=f"Question:\n{_question(state)}\n\nDocument:\n{d['content']}"),
            ]
            for d in docs
        ]
        grades = grader.batch(batches, {**config, "run_name": "grade_chunk"})
        relevant = [d for d, g in zip(docs, grades, strict=True) if _is_relevant(g)]
        return {"relevant_documents": relevant, "context": _format_context(relevant)}

    def rewrite_query(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Rewrite the question into a better search query (Corrective RAG)."""
        messages = [
            SystemMessage(content=REWRITE_SYSTEM_PROMPT),
            HumanMessage(content=state.get("search_query") or _question(state)),
        ]
        answer = model.invoke(messages, {**config, "run_name": "rewrite_llm"})
        text = answer.content if isinstance(answer.content, str) else str(answer.content)
        return {"search_query": text.strip(), "retry_count": state.get("retry_count", 0) + 1}

    def rag_agent(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Answer only from relevant chunks and cite their sections; refuse when none."""
        lang = detect_language(state["query"])
        docs = state.get("relevant_documents", [])
        if not docs:
            text = NO_INFO_MESSAGES[lang]
            return {"response": text, "sources": [], "messages": [AIMessage(content=text)]}
        messages = [
            SystemMessage(
                content=RAG_SYSTEM_PROMPT.format(
                    context=_format_context(docs), language=LANGUAGE_NAMES[lang]
                )
            ),
            HumanMessage(content=_question(state)),
        ]
        answer = model.invoke(messages, config)
        text = answer.content if isinstance(answer.content, str) else str(answer.content)
        available = [d["section_id"] for d in docs]
        text = _drop_unknown_citations(text, set(available))
        cited = [s for s in dict.fromkeys(_CITATION_RE.findall(text)) if s in available]
        if cited:  # no citation means no claim to support, usually "no information"
            text += _sources_footer(cited, docs, lang)
        return {"response": text, "sources": cited, "messages": [AIMessage(content=text)]}

    def plan_action(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Turn the request into a Jira action plan, then check it against Jira (Action Agent).

        The model only proposes; ticket keys, people, statuses and permissions are resolved
        here so the approval card shows exactly what will change.
        """
        planner = model.with_structured_output(ActionPlan)
        history = state.get("messages", [])[:-1]
        lang = detect_language(state["query"])
        messages = [
            SystemMessage(
                content=ACTION_SYSTEM_PROMPT.format(
                    project=settings.jira_project_key, language=LANGUAGE_NAMES[lang]
                )
            ),
            SystemMessage(content="Recent conversation:\n" + recent_conversation(history)),
            HumanMessage(content=state["query"]),
        ]
        plan = planner.invoke(messages, {**config, "run_name": "action_plan"})
        data = dict(plan if isinstance(plan, dict) else plan.model_dump())
        client = atlassian or get_atlassian()
        try:
            data = prepare_action(client, data, state["query"], history, state.get("role", ""))
        except AtlassianError as exc:
            data["error"] = ACTION_MESSAGES["failed_write"][lang].format(error=exc)
        if data.get("error_key"):
            data["error"] = ACTION_MESSAGES[data["error_key"]][lang].format(**data)
        return {"action_plan": data}

    def approve_action(state: GraphState) -> dict[str, Any]:
        """Pause until the user confirms or cancels the change (human in the loop, FR-18)."""
        plan = state.get("action_plan", {})
        lang = detect_language(state["query"])
        project = settings.jira_project_key
        tool = plan.get("tool", "create_ticket")
        message_key = {"update_ticket": "confirm_update", "delete_ticket": "confirm_delete"}
        decision = interrupt(
            {
                "type": "approval",
                "tool": tool,
                "project": project,
                "key": plan.get("issue_key", ""),
                "summary": plan.get("summary", ""),
                "description": plan.get("description", ""),
                "issue_type": plan.get("issue_type") or settings.jira_issue_type,
                "estimate_days": plan.get("estimate_days"),
                "story_points": plan.get("story_points"),
                "target": plan.get("target"),
                "changes": plan.get("changes", []),
                "message": ACTION_MESSAGES[message_key.get(tool, "confirm")][lang].format(
                    project=project, key=plan.get("issue_key", "")
                ),
            }
        )
        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        return {"action_plan": {**plan, "approved": approved}}

    def run_action(state: GraphState) -> dict[str, Any]:
        """Execute the planned action and write the answer."""
        plan = state.get("action_plan", {})
        tool = plan.get("tool", "create_ticket")
        lang = detect_language(state["query"])
        client = atlassian or get_atlassian()
        if plan.get("error"):
            action = {"tool": tool, "status": "rejected", "error": plan["error"]}
            text = plan["error"]
        elif tool == "create_ticket":
            action, text = _create_ticket(client, plan, lang)
        elif tool in ("update_ticket", "delete_ticket"):
            action, text = _change_ticket(client, plan, lang)
        elif tool == "list_tickets":
            action, text = _list_tickets(client, plan, lang)
        elif tool == "estimate_effort":
            text = ACTION_MESSAGES["estimate"][lang].format(
                summary=plan.get("summary") or state["query"],
                days=round(float(plan.get("estimate_days") or 1), 1),
                points=plan.get("story_points") or 1,
                rationale=plan.get("rationale", ""),
            )
            action = {"tool": tool, "status": "done"}
        else:
            action, text = _weekly_report(client, lang)
        return {"action": action, "response": text, "messages": [AIMessage(content=text)]}

    def _change_ticket(client: Any, plan: dict[str, Any], lang: str) -> tuple[dict, str]:
        tool, key = plan["tool"], plan.get("issue_key", "")
        if not plan.get("approved"):
            return {"tool": tool, "status": "cancelled", "key": key}, ACTION_MESSAGES[
                "cancelled_change"
            ][lang].format(key=key)
        try:
            if tool == "delete_ticket":
                client.delete_issue(key)
            else:
                resolved = plan.get("resolved", {})
                client.update_issue(
                    key,
                    assignee_id=resolved.get("assignee_id"),
                    priority=resolved.get("priority"),
                    transition_id=resolved.get("transition_id"),
                    comment=resolved.get("comment"),
                )
                if resolved.get("status_wanted"):
                    chosen = pick_transition(client.transitions(key), resolved["status_wanted"])
                    if chosen is None:
                        raise AtlassianError(
                            ACTION_MESSAGES["partial_status"][lang].format(
                                key=key, wanted=resolved["status_wanted"]
                            )
                        )
                    client.update_issue(key, transition_id=chosen["id"])
        except AtlassianError as exc:
            return {"tool": tool, "status": "failed", "key": key, "error": str(exc)}, (
                ACTION_MESSAGES["failed_write"][lang].format(error=exc)
            )
        if tool == "delete_ticket":
            return {"tool": tool, "status": "done", "key": key}, ACTION_MESSAGES["deleted"][
                lang
            ].format(key=key, summary=(plan.get("target") or {}).get("summary", ""))
        changes = "; ".join(
            f"{c['label']}: {c['before']} → {c['after']}"
            if c.get("before")
            else f"{c['label']}: {c['after']}"
            for c in plan.get("changes", [])
        )
        url = (plan.get("target") or {}).get("url", "")
        text = ACTION_MESSAGES["updated"][lang].format(key=key, changes=changes, url=url)
        return {"tool": tool, "status": "done", "key": key, "url": url}, text

    def _list_tickets(client: Any, plan: dict[str, Any], lang: str) -> tuple[dict, str]:
        resolved = plan.get("resolved", {})
        try:
            issues = client.search_issues(
                assignee_id=resolved.get("assignee_id") or "",
                status_category=resolved.get("status_category", ""),
                issue_type=plan.get("issue_type") or "",
                limit=20,
            )
        except AtlassianError as exc:
            return {"tool": "list_tickets", "status": "failed", "error": str(exc)}, (
                ACTION_MESSAGES["report_failed"][lang].format(error=exc)
            )
        project = settings.jira_project_key
        if not issues:
            return {"tool": "list_tickets", "status": "done", "issues": 0}, ACTION_MESSAGES[
                "list_empty"
            ][lang].format(project=project)
        lines = [
            "**"
            + ACTION_MESSAGES["list_title"][lang].format(project=project, count=len(issues))
            + "**"
        ]
        lines += [
            f"- {i['key']} · {i.get('status', '')} · {i.get('summary', '')} "
            f"({i.get('assignee') or 'Unassigned'})"
            for i in issues
        ]
        return {"tool": "list_tickets", "status": "done", "issues": len(issues)}, "\n".join(lines)

    def _create_ticket(client: Any, plan: dict[str, Any], lang: str) -> tuple[dict, str]:
        if not plan.get("approved"):
            return {"tool": "create_ticket", "status": "cancelled"}, ACTION_MESSAGES["cancelled"][
                lang
            ]
        description = (
            f"{plan.get('description', '')}\n\nEstimate: {plan.get('estimate_days')} days "
            f"({plan.get('story_points')} story points). Created by DevMate."
        )
        issue_type = plan.get("issue_type") or settings.jira_issue_type
        try:
            try:
                created = client.create_issue(
                    plan.get("summary", ""), description, issue_type, ["devmate"]
                )
            except AtlassianError:
                if issue_type == settings.jira_issue_type:
                    raise
                # the project may not have this issue type: retry with the configured default
                created = client.create_issue(
                    plan.get("summary", ""), description, settings.jira_issue_type, ["devmate"]
                )
        except AtlassianError as exc:
            return {"tool": "create_ticket", "status": "failed", "error": str(exc)}, (
                ACTION_MESSAGES["failed"][lang].format(error=exc)
            )
        text = ACTION_MESSAGES["created"][lang].format(summary=plan.get("summary", ""), **created)
        return {"tool": "create_ticket", "status": "done", **created}, text

    def _weekly_report(client: Any, lang: str) -> tuple[dict, str]:
        project = settings.jira_project_key
        try:
            issues = client.recent_issues(7)
        except AtlassianError as exc:
            return {"tool": "weekly_report", "status": "failed", "error": str(exc)}, (
                ACTION_MESSAGES["report_failed"][lang].format(error=exc)
            )
        if not issues:
            return {"tool": "weekly_report", "status": "done", "issues": 0}, ACTION_MESSAGES[
                "report_empty"
            ][lang].format(project=project)
        by_status: dict[str, list[dict[str, Any]]] = {}
        for issue in issues:
            by_status.setdefault(issue.get("status") or "?", []).append(issue)
        lines = [
            "**"
            + ACTION_MESSAGES["report_title"][lang].format(project=project, count=len(issues))
            + "**"
        ]
        for status, items in sorted(by_status.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"\n**{status}** ({len(items)})")
            lines += [
                f"- {i['key']}: {i.get('summary', '')} ({i.get('assignee') or 'Unassigned'})"
                for i in items
            ]
        report = {"tool": "weekly_report", "status": "done", "issues": len(issues)}
        return report, "\n".join(lines)

    def accept_all(state: GraphState) -> dict[str, Any]:
        """Plain RAG: use every retrieved chunk without grading."""
        return {"relevant_documents": state.get("documents", [])}

    def after_router(
        state: GraphState,
    ) -> Literal["clarify", "general_agent", "retrieve", "plan_action"]:
        """Conditional edge leaving the router."""
        if state.get("needs_clarification"):
            return "clarify"
        if state.get("route") == "action":
            return "plan_action"
        return "retrieve" if state.get("route") == "rag" else "general_agent"

    def after_plan(state: GraphState) -> Literal["approve_action", "run_action"]:
        """Every write to Jira (create, update, delete) waits for the user's approval."""
        plan = state.get("action_plan", {})
        if plan.get("tool") in WRITE_TOOLS and not plan.get("error"):
            return "approve_action"
        return "run_action"

    def after_grading(state: GraphState) -> Literal["rag_agent", "rewrite_query"]:
        """Retry with a rewritten query while no chunk is relevant, at most MAX_REWRITES times."""
        if state.get("relevant_documents"):
            return "rag_agent"
        if state.get("retry_count", 0) < settings.max_rewrites:
            return "rewrite_query"
        return "rag_agent"

    workflow = StateGraph(GraphState)
    workflow.add_node("router", router)
    workflow.add_node("general_agent", general_agent)
    workflow.add_node("clarify", clarify)
    workflow.add_node("retrieve", retrieve)
    if corrective:
        workflow.add_node("grade_documents", grade_documents)
        workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("rag_agent", rag_agent)
    workflow.add_node("plan_action", plan_action)
    workflow.add_node("approve_action", approve_action)
    workflow.add_node("run_action", run_action)

    workflow.add_edge(START, "router")
    workflow.add_conditional_edges("router", after_router)
    if corrective:
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges("grade_documents", after_grading)
        workflow.add_edge("rewrite_query", "retrieve")
    else:
        workflow.add_node("accept_all", accept_all)
        workflow.add_edge("retrieve", "accept_all")
        workflow.add_edge("accept_all", "rag_agent")
    workflow.add_edge("general_agent", END)
    workflow.add_edge("clarify", END)
    workflow.add_edge("rag_agent", END)
    workflow.add_conditional_edges("plan_action", after_plan)
    workflow.add_edge("approve_action", "run_action")
    workflow.add_edge("run_action", END)
    return workflow.compile(checkpointer=checkpointer or MemorySaver())


def _is_relevant(grade: Any) -> bool:
    if isinstance(grade, dict):
        return bool(grade.get("relevant"))
    return bool(getattr(grade, "relevant", False))


@lru_cache(maxsize=1)
def get_graph() -> Any:
    """Return the process-wide compiled graph (one MemorySaver shared by all sessions)."""
    return build_graph()


def build_inputs(query: str, role: str = "employee") -> GraphState:
    """Build the input of one turn; per-turn fields are reset, history is kept by MemorySaver."""
    return {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "role": database.normalize_role(role),
        "search_query": query,
        "standalone_query": "",
        "context": "",
        "response": "",
        "documents": [],
        "relevant_documents": [],
        "sources": [],
        "retry_count": 0,
        "needs_clarification": False,
        "action_plan": {},
        "action": {},
    }


def build_config(
    session_id: str,
    callbacks: list[Any] | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> RunnableConfig:
    """Build the run config: thread for memory, callbacks for tracing, metadata and tags."""
    return {
        "configurable": {"thread_id": session_id},
        "callbacks": callbacks or [],
        "metadata": metadata or {},
        "tags": tags or [],
        "run_name": "devmate_turn",
        "recursion_limit": 25,  # hard stop on top of MAX_REWRITES (NFR-02)
    }


def result_from_state(values: dict[str, Any]) -> dict[str, Any]:
    """Extract the public result of a turn from the final graph state."""
    route = values.get("route", "general")
    return {
        "response": values.get("response", ""),
        "route": route,
        "label": route_label(route),
        "confidence": values.get("confidence", 0.0),
        "reason": values.get("reason", ""),
        "sources": values.get("sources", []),
        "retry_count": values.get("retry_count", 0),
        "needs_clarification": values.get("needs_clarification", False),
        "prompt_version": values.get("prompt_version", ""),
        "action": values.get("action") or {},
        "pending_action": None,
    }


def pending_interrupt(snapshot: Any) -> dict[str, Any] | None:
    """Return the payload of the interrupt the thread is waiting on, if any."""
    for task in getattr(snapshot, "tasks", ()) or ():
        for item in getattr(task, "interrupts", ()) or ():
            value = getattr(item, "value", None)
            if isinstance(value, dict):
                return value
    return None


def turn_result(snapshot: Any) -> dict[str, Any]:
    """Public result of a turn from a state snapshot, including a pending approval."""
    result = result_from_state(snapshot.values)
    pending = pending_interrupt(snapshot)
    if pending:
        result["pending_action"] = pending
        result["response"] = pending.get("message", "")
    return result


def build_resume(approved: bool) -> Command:
    """Input that resumes a thread paused at ``approve_action``."""
    return Command(resume={"approved": bool(approved)})


def run_query(
    query: str,
    session_id: str,
    role: str = "employee",
    callbacks: list[Any] | None = None,
    metadata: dict[str, Any] | None = None,
    graph: Any | None = None,
    resume: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one chat turn (public contract, section 8.1 of the requirements).

    Args:
        query: User question.
        session_id: Conversation ID; used as LangGraph ``thread_id``.
        role: Role of the user, used to filter documents.
        callbacks: LangChain callbacks, e.g. the Langfuse ``CallbackHandler``.
        metadata: Extra metadata attached to the run.
        graph: Compiled graph to use (tests); defaults to :func:`get_graph`.
        resume: ``{"approved": bool}`` to answer a pending ticket approval instead of asking a
            new question (``query`` is then ignored).

    Returns:
        ``response``, ``route``, ``label``, ``confidence``, ``reason``, ``sources``,
        ``retry_count``, ``needs_clarification``, ``prompt_version``, ``action`` and
        ``pending_action`` (the approval request when the turn paused, else None).

    Raises:
        Exception: Errors of the LLM provider are propagated; callers show them to the user.
    """
    app_graph = graph or get_graph()
    config = build_config(session_id, callbacks, metadata)
    inputs = build_resume(bool(resume.get("approved"))) if resume else build_inputs(query, role)
    app_graph.invoke(inputs, config)
    return turn_result(app_graph.get_state(config))
