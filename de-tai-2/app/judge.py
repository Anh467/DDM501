"""LLM-as-judge: faithfulness of RAG answers and helpfulness of general answers (FR-16).

Owner: Nhật Anh (N7). The backend scores every RAG turn in the background and writes the
result as the Langfuse score ``faithfulness`` (0-1). Low scores feed ``failure_cases`` (FR-14).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

FAITHFULNESS_PROMPT = """You are a strict evaluator. Given a CONTEXT from a company handbook and
an ANSWER, rate how faithful the answer is to the context:
1.0 = every factual claim is supported by the context (or the answer correctly says the
information is not available); 0.5 = partly supported; 0.0 = mostly unsupported or contradicts
the context. Ignore style and language (the answer may be in Vietnamese)."""

HELPFULNESS_PROMPT = """You are an evaluator. Rate from 0 to 1 how well the ANSWER addresses the
QUESTION (correct, relevant, complete enough). 1.0 = fully helpful, 0.0 = useless or wrong."""


class JudgeScore(BaseModel):
    """Structured output of the judge."""

    score: float = Field(ge=0.0, le=1.0, description="Score from 0 to 1")
    reason: str = Field(description="One short sentence")


def _judge(
    llm: BaseChatModel, system: str, human: str, config: dict[str, Any] | None
) -> JudgeScore:
    structured = llm.with_structured_output(JudgeScore)
    result = structured.invoke(
        [SystemMessage(content=system), HumanMessage(content=human)],
        {**(config or {}), "run_name": "llm_judge"},
    )
    return result if isinstance(result, JudgeScore) else JudgeScore(**result)


def judge_faithfulness(
    question: str,
    context: str,
    answer: str,
    llm: BaseChatModel | None = None,
    config: dict[str, Any] | None = None,
) -> JudgeScore:
    """Score how well a RAG answer is grounded in the retrieved context."""
    from app.llm import get_chat_model

    human = f"QUESTION:\n{question}\n\nCONTEXT:\n{context or '(empty)'}\n\nANSWER:\n{answer}"
    return _judge(llm or get_chat_model(), FAITHFULNESS_PROMPT, human, config)


def judge_helpfulness(
    question: str,
    answer: str,
    llm: BaseChatModel | None = None,
    config: dict[str, Any] | None = None,
) -> JudgeScore:
    """Score how helpful an answer is for the question."""
    from app.llm import get_chat_model

    human = f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
    return _judge(llm or get_chat_model(), HELPFULNESS_PROMPT, human, config)


def score_turn_faithfulness(trace_id: str, query: str, context: str, response: str) -> float | None:
    """Judge one RAG turn and write ``faithfulness`` to its trace; never raises."""
    from app import observability

    try:
        result = judge_faithfulness(query, context, response)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Judge failed for %s: %s", trace_id, exc)
        return None
    observability.log_score(trace_id, "faithfulness", result.score, result.reason)
    return result.score
