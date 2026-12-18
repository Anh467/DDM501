"""Evaluation scripts: models, sampling, cost precision, judge context and the held-out check."""

from __future__ import annotations

import uuid
from collections import Counter

import pytest

from app.config import get_settings
from app.fake_llm import FakeChatModel
from app.graph import build_graph, run_query
from app.llm import get_chat_model
from scripts import improve_router, run_eval


@pytest.fixture
def openai_provider(monkeypatch):
    """Build real ChatOpenAI objects (no request is sent)."""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    get_settings.cache_clear()
    yield
    monkeypatch.undo()
    get_settings.cache_clear()


def test_temperature_is_only_sent_to_models_that_accept_it(openai_provider):
    assert get_chat_model("gpt-4o-mini").temperature == 0
    assert get_chat_model("gpt-6-luna").temperature is None


def test_every_compared_model_has_a_price():
    for model in run_eval.COMPARED_MODELS.split(","):
        assert run_eval.price_of(model) is not None, model
    assert run_eval.price_of("gpt-4o-mini-2024-07-18") == run_eval.PRICES["gpt-4o-mini"]
    assert run_eval.price_of("some-unknown-model") is None


def test_cost_sample_covers_every_route():
    rows = improve_router.load_jsonl(improve_router.TESTSET)
    sample = run_eval.sample_per_route(rows, 10)
    assert Counter(r["expected_route"] for r in sample) == {"rag": 10, "general": 10, "action": 10}


def test_small_costs_are_not_rounded_away():
    assert run_eval.mean_usd([0.000135]) == 0.000135
    assert run_eval.mean_usd([0.00009]) != run_eval.mean_usd([0.000135])
    assert run_eval.mean_usd([]) == 0.0


def test_judge_gets_the_context_the_answer_was_based_on():
    graph, session = build_graph(llm=FakeChatModel()), str(uuid.uuid4())
    result = run_query("What is the status of DEV-105?", session, graph=graph)
    assert result["sources"] == ["DEV-105"]
    assert "Upgrade Postgres" in run_eval.context_used(graph, session)

    session = str(uuid.uuid4())
    run_query("Do we have a policy for bringing pets to the office?", session, graph=graph)
    assert "refusal" in run_eval.context_used(graph, session)


def test_held_out_accuracy_ignores_the_questions_used_to_write_the_prompt():
    testset = [{"query": q, "expected_route": "rag"} for q in ("a", "b", "c", "d")]
    predictions = [{"query": q, "correct": q in ("a", "c", "d")} for q in ("a", "b", "c", "d")]
    assert improve_router.dev_queries(testset) == {"a", "c"}
    assert improve_router.held_out_accuracy(predictions, testset) == 0.5


def test_failure_names_the_wrong_and_the_correct_route():
    """A bare "question -> general" was read as "wrongly sent to general" and learnt backwards."""
    case = {"query": "Why work remotely?", "expected_route": "general", "predicted": "rag"}
    line = improve_router.describe_failure(case)
    assert 'correct route: "general"' in line
    assert 'wrongly sent to "rag"' in line
    # a bad answer on the right route (for example a 👎 about the wording) is not a wrong route
    assert "wrongly" not in improve_router.describe_failure({**case, "predicted": "general"})
    assert "wrongly" not in improve_router.describe_failure(
        {"query": "Why work remotely?", "expected_route": "general"}
    )


def test_labelled_failures_keep_the_route_that_was_taken(tmp_path, monkeypatch):
    failures = tmp_path / "failure_cases.jsonl"
    failures.write_text(
        '{"query": "How do I roll back?", "route_taken": "general", "expected_route": "rag"}\n'
        '{"query": "not labelled yet", "route_taken": "rag", "expected_route": ""}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(improve_router, "FAILURES_FILE", failures)
    cases = improve_router.labelled_failures(use_langfuse=False)
    assert [(c["query"], c["predicted"], c["expected_route"]) for c in cases] == [
        ("How do I roll back?", "general", "rag")
    ]
