"""Định nghĩa LangGraph: State, router LLM, general agent, RAG agent (Task 3–5).

TODO:
- class GraphState(TypedDict): messages, query, context, route, response.
- routing_node: LLM với structured output -> {"route": "rag" | "general"}.
- general_agent_node, rag_agent_node (prompt "Answer ONLY using the provided retrieved context...").
- build_graph(): StateGraph, entry point, add_conditional_edges, cả hai nhánh -> END, MemorySaver.
"""

from __future__ import annotations

from typing import Literal, TypedDict


class GraphState(TypedDict, total=False):
    """Trạng thái dùng chung giữa các node."""

    messages: list
    query: str
    context: list[str]
    route: Literal["rag", "general"]
    response: str


def build_graph() -> object:
    """Dựng và compile graph. Chưa implement."""
    raise NotImplementedError("TODO: build StateGraph")
