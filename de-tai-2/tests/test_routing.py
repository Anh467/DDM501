"""Router, graph wiring and Corrective RAG tests (C8, FR-02 to FR-05, FR-11 to FR-13).

Tests without a marker run offline with the fake model. Tests marked ``llm`` call the real
router (``pytest -m llm``) and check the routing quality itself.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.fake_llm import FakeChatModel
from app.graph import ROUTE_LABELS, build_graph, route_label, run_query
from app.prompts import read_local_router_prompt
from app.router import RouteDecision, classify, detect_language, keyword_classify

TESTSET = Path(__file__).resolve().parent.parent / "eval" / "router_testset.jsonl"


def _session() -> str:
    return str(uuid.uuid4())


@pytest.fixture()
def graph():
    """A fresh offline graph with its own memory."""
    return build_graph(llm=FakeChatModel())


# --------------------------------------------------------------------- keyword router (E1)
def test_greeting_routes_to_general_keyword():
    assert keyword_classify("Xin chào").route == "general"


def test_hotel_policy_routes_to_rag_keyword():
    assert keyword_classify("Chính sách khách sạn khi đi công tác là gì?").route == "rag"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Hello there!", "general"),
        ("Explain the difference between a list and a tuple in Python", "general"),
        ("How many days per week must I be onsite in the hybrid model?", "rag"),
        ("What laptop do engineers get at Tekora?", "rag"),
        ("Quy trình xử lý sự cố P1 như thế nào?", "rag"),
        ("What is our Python naming convention?", "rag"),
    ],
)
def test_keyword_router_cases(query: str, expected: str):
    assert keyword_classify(query).route == expected


def test_detect_language():
    assert detect_language("Chính sách nghỉ phép là gì?") == "vi"
    assert detect_language("What is the leave policy?") == "en"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Is there a ban on personal USB drives?", "en"),
        ("What is Tran Minh working on?", "en"),
        ("quy trinh code review the nao", "vi"),
        ("nghi phep nam duoc may ngay", "vi"),
        ("ban giup minh voi", "vi"),
    ],
)
def test_detect_language_without_accents(text: str, expected: str):
    assert detect_language(text) == expected


# --------------------------------------------------------------------- graph routing
def test_greeting_routes_to_general_agent(graph):
    result = run_query("Xin chào", _session(), graph=graph)
    assert result["route"] == "general"
    assert result["label"] == "[Routed via General Agent]"
    assert result["response"]


def test_lodging_policy_routes_to_rag_agent_with_sources(graph):
    result = run_query(
        "What is the hotel lodging policy for business travel?", _session(), graph=graph
    )
    assert result["route"] == "rag"
    assert result["label"] == "[Routed via RAG Agent]"
    assert "SEC-01" in result["sources"]
    assert "SEC-01" in result["response"]  # citation is visible in the answer (FR-13)


def test_unknown_policy_is_refused_without_sources(graph):
    result = run_query(
        "Do we have a policy for bringing pets to the office?", _session(), graph=graph
    )
    assert result["route"] == "rag"
    assert result["sources"] == []
    assert "no information" in result["response"]


def test_refusal_by_the_model_names_no_source():
    class Refusing(FakeChatModel):
        @staticmethod
        def _rag_answer(question: str, context: str) -> str:  # noqa: ARG004
            return "The internal documents have no information about spa vouchers."

    graph = build_graph(llm=Refusing())
    result = run_query(
        "What is the hotel lodging policy for business travel?", _session(), graph=graph
    )
    assert result["sources"] == [] and "Sources" not in result["response"]


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("What is the hotel lodging policy for business travel?", "English"),
        ("Chính sách khách sạn khi đi công tác là gì?", "Vietnamese"),
    ],
)
def test_rag_prompt_names_the_language_to_answer_in(question: str, language: str):
    """Asked for "the same language as the question", the model often answered in Vietnamese."""
    prompts: list[str] = []

    class Recording(FakeChatModel):
        def _answer(self, messages):
            if "Retrieved context:" in str(messages[0].content):
                prompts.append(str(messages[0].content))
            return super()._answer(messages)

    model = Recording(grade_fn=lambda question, document: True)  # noqa: ARG005
    run_query(question, _session(), graph=build_graph(llm=model))
    assert f"Write the whole answer in {language}" in prompts[0]


def test_route_labels_exist_for_both_routes():
    assert route_label("rag") == ROUTE_LABELS["rag"]
    assert route_label("general") == ROUTE_LABELS["general"]
    assert route_label("unexpected") == ROUTE_LABELS["general"]


def test_result_contains_contract_fields(graph):
    result = run_query("Hello", _session(), graph=graph)
    for key in ("response", "route", "confidence", "reason", "sources", "prompt_version"):
        assert key in result
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["prompt_version"] == "local-v1"


# --------------------------------------------------------------------- confidence (FR-12)
def test_low_confidence_asks_for_clarification():
    def unsure(_: str) -> RouteDecision:
        return RouteDecision(route="rag", confidence=0.3, reason="ambiguous")

    graph = build_graph(llm=FakeChatModel(route_fn=unsure))
    result = run_query("that thing from before?", _session(), graph=graph)
    assert result["needs_clarification"] is True
    assert result["route"] in ROUTE_LABELS  # label still shown on every turn
    assert "rephrase" in result["response"]


# --------------------------------------------------------------------- Corrective RAG (FR-11)
def test_corrective_rag_stops_after_two_rewrites():
    calls = {"rewrite": 0}

    def rewrite(question: str) -> str:
        calls["rewrite"] += 1
        return f"{question} again"

    model = FakeChatModel(grade_fn=lambda q, d: False, rewrite_fn=rewrite)
    result = run_query("What is the lodging policy?", _session(), graph=build_graph(llm=model))
    assert result["retry_count"] == 2
    assert calls["rewrite"] == 2
    assert result["sources"] == []


def test_corrective_rag_recovers_after_rewrite():
    attempts = {"rewrites": 0}

    def grade(question: str, document: str) -> bool:
        # Nothing is relevant on the first retrieval, SEC-01 is relevant after one rewrite.
        return attempts["rewrites"] >= 1 and "SEC-01" in document

    def rewrite(question: str) -> str:
        attempts["rewrites"] += 1
        return "business travel lodging hotel"

    model = FakeChatModel(
        route_fn=lambda q: RouteDecision(route="rag", confidence=0.9, reason="policy"),
        grade_fn=grade,
        rewrite_fn=rewrite,
    )
    result = run_query("Where do I sleep on trips?", _session(), graph=build_graph(llm=model))
    assert result["route"] == "rag"
    assert result["retry_count"] == 1
    assert "SEC-01" in result["sources"]


def test_rag_uses_role_filter_in_graph():
    question = "What are the salary bands for engineers?"
    employee = run_query(
        question, _session(), role="employee", graph=build_graph(llm=FakeChatModel())
    )
    manager = run_query(
        question, _session(), role="manager", graph=build_graph(llm=FakeChatModel())
    )
    assert "SEC-11" not in employee["sources"]
    assert "SEC-11" in manager["sources"]


# --------------------------------------------------------------------- memory (FR-03, FR-05)
def test_memory_is_kept_per_session(graph):
    session_a, session_b = _session(), _session()
    run_query("Explain recursion", session_a, graph=graph)
    run_query("Explain recursion again", session_a, graph=graph)
    config_a = {"configurable": {"thread_id": session_a}}
    config_b = {"configurable": {"thread_id": session_b}}
    run_query("Hello", session_b, graph=graph)
    assert len(graph.get_state(config_a).values["messages"]) == 4
    assert len(graph.get_state(config_b).values["messages"]) == 2


def test_per_turn_fields_are_reset(graph):
    session = _session()
    run_query("What is the hotel lodging policy for business travel?", session, graph=graph)
    second = run_query("Hello", session, graph=graph)
    assert second["sources"] == []
    assert second["retry_count"] == 0


# --------------------------------------------------------------------- test set
def test_router_testset_is_well_formed():
    rows = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) >= 100
    assert {r["expected_route"] for r in rows} == {"rag", "general", "action"}
    assert {r["lang"] for r in rows} == {"vi", "en"}
    assert all(set(r) >= {"query", "expected_route", "lang", "type"} for r in rows)


# --------------------------------------------------------------------- real LLM router
@pytest.mark.llm
def test_llm_greeting_routes_to_general(real_llm):
    assert (
        classify("Xin chào", llm=real_llm, prompt=read_local_router_prompt("v1")).route == "general"
    )


@pytest.mark.llm
def test_llm_lodging_policy_routes_to_rag(real_llm):
    decision = classify(
        "Chính sách lưu trú khi đi công tác là gì?",
        llm=real_llm,
        prompt=read_local_router_prompt("v1"),
    )
    assert decision.route == "rag"
    assert decision.confidence >= 0.6


@pytest.mark.llm
def test_llm_asks_back_on_a_vague_message_but_not_on_a_follow_up(real_llm):
    graph = build_graph(llm=real_llm)
    vague = run_query("it doesn't work", _session(), graph=graph)
    assert vague["needs_clarification"], vague["confidence"]
    session = _session()
    run_query("What is the hotel limit for business trips?", session, graph=graph)
    assert not run_query("And in Tokyo?", session, graph=graph)["needs_clarification"]


@pytest.mark.llm
def test_llm_router_accuracy_on_sample(real_llm):
    rows = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line]
    sample = rows[::5]  # 20 questions, both languages and all types
    prompt = read_local_router_prompt("v1")
    correct = sum(
        classify(r["query"], llm=real_llm, prompt=prompt).route == r["expected_route"]
        for r in sample
    )
    assert correct / len(sample) >= 0.9


@pytest.mark.llm
@pytest.mark.parametrize(
    ("question", "rule"),
    [
        (
            "Can I deploy on 24 December?",
            "No production deployment from 20 December to 3 January except P1 hotfixes.",
        ),
        ("Can I claim a bar bill?", "Alcohol, minibar and fines are never reimbursable."),
    ],
)
def test_llm_grader_keeps_a_rule_that_says_no(real_llm, question: str, rule: str):
    """Such rules were graded as irrelevant, and the user was told there is no information."""
    chunk = Document(
        f"[SEC-99] Rules\n{rule}",
        metadata={"section_id": "SEC-99", "title": "Rules", "access": "all"},
    )
    graph = build_graph(
        llm=real_llm,
        retriever=lambda q, k, role: [chunk],  # noqa: ARG005
        router_prompt=read_local_router_prompt("v2"),
    )
    result = run_query(question, _session(), graph=graph)
    assert result["sources"] == ["SEC-99"], result["response"]


@pytest.mark.llm
def test_llm_answers_in_the_language_of_the_question(real_llm):
    graph = build_graph(llm=real_llm)
    for question, language in (
        ("How many annual leave days do I get?", "en"),
        ("How long is a sprint at Tekora?", "en"),
        ("How many approvals does a pull request need?", "en"),
        ("Một năm được nghỉ phép bao nhiêu ngày?", "vi"),
    ):
        result = run_query(question, _session(), graph=graph)
        assert result["sources"], question
        answer = result["response"].split("\n\nSources:")[0].split("\n\nNguồn:")[0]
        assert detect_language(answer) == language, answer


def test_router_prompt_falls_back_when_langfuse_is_down(monkeypatch):
    """Langfuse unreachable must not hang the router (max_retries=0 looped forever)."""
    import concurrent.futures

    from app import prompts
    from app.config import get_settings

    monkeypatch.setenv("PROMPT_SOURCE", "langfuse")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")  # nothing listens here
    get_settings.cache_clear()
    prompts._langfuse_client.cache_clear()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(prompts.load_router_prompt)
            prompt = future.result(timeout=20)
        assert (
            prompt.version
            == prompts.read_local_router_prompt(get_settings().router_prompt_version).version
        )
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()
        prompts._langfuse_client.cache_clear()
