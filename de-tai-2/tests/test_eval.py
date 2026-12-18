"""Evaluation scripts: sampling, cost precision, judge context and the held-out check."""

from __future__ import annotations

import uuid
from collections import Counter

from app.fake_llm import FakeChatModel
from app.graph import build_graph, run_query
from scripts import improve_router, run_eval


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
