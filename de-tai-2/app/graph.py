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
from app.atlassian import AtlassianError, get_atlassian
from app.config import get_settings
from app.llm import get_chat_model
from app.prompts import (
    ACTION_MESSAGES,
    ACTION_SYSTEM_PROMPT,
    CLARIFY_MESSAGES,
    GENERAL_SYSTEM_PROMPT,
    GRADER_SYSTEM_PROMPT,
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
    documents: list[dict[str, Any]]
    relevant_documents: list[dict[str, Any]]
    retry_count: int
    sources: list[str]
    action_plan: dict[str, Any]
    action: dict[str, Any]


class GradeDecision(BaseModel):
    """Structured output of the relevance grader."""

    relevant: bool = Field(description="True if the chunk helps answer the question")


class ActionPlan(BaseModel):
    """Structured output of the Action Agent planner."""

    tool: Literal["create_ticket", "estimate_effort", "weekly_report"] = Field(
        description="Jira action requested by the user"
    )
    summary: str = Field(description="Short ticket title, or the work being estimated")
    description: str = Field(description="Context and acceptance criteria, 2-5 lines")
    issue_type: Literal["Task", "Bug", "Story"] = Field(description="Jira issue type")
    estimate_days: float = Field(ge=0.5, le=30, description="Effort in engineer-days")
    story_points: int = Field(ge=1, le=13, description="Closest Fibonacci story points")
    rationale: str = Field(description="One sentence explaining the estimate")


def route_label(route: str) -> str:
    """Return the label shown under every answer in the UI (C7)."""
    return ROUTE_LABELS.get(route, ROUTE_LABELS["general"])


def classify(query: str, history: list[AnyMessage] | None = None) -> RouteDecision:
    """Classify one query with the production router (public contract for eval and tests)."""
    return _classify(query, history=history)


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

    def retrieve(state: GraphState) -> dict[str, Any]:
        """Fetch chunks the user's role may read."""
        query = state.get("search_query") or state["query"]
        docs = [_doc_to_dict(d) for d in search(query, settings.retrieval_k, state.get("role", ""))]
        return {"documents": docs, "context": _format_context(docs)}

    def grade_documents(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Keep only chunks the LLM grades as relevant to the original question."""
        docs = state.get("documents", [])
        if not docs:
            return {"relevant_documents": []}
        grader = model.with_structured_output(GradeDecision)
        batches = [
            [
                SystemMessage(content=GRADER_SYSTEM_PROMPT),
                HumanMessage(content=f"Question:\n{state['query']}\n\nDocument:\n{d['content']}"),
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
            HumanMessage(content=state.get("search_query") or state["query"]),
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
            SystemMessage(content=RAG_SYSTEM_PROMPT.format(context=_format_context(docs))),
            HumanMessage(content=state["query"]),
        ]
        answer = model.invoke(messages, config)
        text = answer.content if isinstance(answer.content, str) else str(answer.content)
        available = [d["section_id"] for d in docs]
        cited = [s for s in dict.fromkeys(_CITATION_RE.findall(text)) if s in available]
        sources = cited or list(dict.fromkeys(available))
        text += _sources_footer(sources, docs, lang)
        return {"response": text, "sources": sources, "messages": [AIMessage(content=text)]}

    def plan_action(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        """Turn the request into a structured Jira action plan (Action Agent)."""
        planner = model.with_structured_output(ActionPlan)
        messages = [
            SystemMessage(content=ACTION_SYSTEM_PROMPT),
            HumanMessage(content=state["query"]),
        ]
        plan = planner.invoke(messages, {**config, "run_name": "action_plan"})
        data = plan if isinstance(plan, dict) else plan.model_dump()
        return {"action_plan": dict(data)}

    def approve_action(state: GraphState) -> dict[str, Any]:
        """Pause until the user confirms or cancels the ticket (human in the loop, FR-18)."""
        plan = state.get("action_plan", {})
        lang = detect_language(state["query"])
        project = settings.jira_project_key
        decision = interrupt(
            {
                "type": "approval",
                "tool": plan.get("tool", "create_ticket"),
                "project": project,
                "summary": plan.get("summary", ""),
                "description": plan.get("description", ""),
                "issue_type": plan.get("issue_type", settings.jira_issue_type),
                "estimate_days": plan.get("estimate_days"),
                "story_points": plan.get("story_points"),
                "message": ACTION_MESSAGES["confirm"][lang].format(project=project),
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
        if tool == "create_ticket":
            action, text = _create_ticket(client, plan, lang)
        elif tool == "estimate_effort":
            text = ACTION_MESSAGES["estimate"][lang].format(
                summary=plan.get("summary", ""),
                days=round(float(plan.get("estimate_days") or 1), 1),
                points=plan.get("story_points") or 1,
                rationale=plan.get("rationale", ""),
            )
            action = {"tool": tool, "status": "done"}
        else:
            action, text = _weekly_report(client, lang)
        return {"action": action, "response": text, "messages": [AIMessage(content=text)]}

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
        """Only ticket creation needs the user's approval."""
        tool = state.get("action_plan", {}).get("tool")
        return "approve_action" if tool == "create_ticket" else "run_action"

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
