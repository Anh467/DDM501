"""Evaluation scripts: models, sampling, cost precision, judge context and the held-out check."""

from __future__ import annotations

import uuid
import warnings
from collections import Counter

import pytest

from app.config import get_settings
from app.fake_llm import FakeChatModel
from app.graph import build_graph, run_query
from app.llm import cost_usd, get_chat_model, price_of
from app.prompts import read_local_router_prompt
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


def test_structured_answers_do_not_flood_the_terminal(openai_provider):
    """The SDK warns on every router, grader and judge call although the answer is fine."""
    noise = (
        "Pydantic serializer warnings:\n  PydanticSerializationUnexpectedValue(Expected `none` - "
        "serialized value may not be as expected [field_name='parsed', input_value=RouteDecision("
    )
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        get_chat_model("gpt-4o-mini")
        warnings.warn(noise, UserWarning, stacklevel=1)
        warnings.warn("a real problem", UserWarning, stacklevel=1)
    messages = [str(w.message) for w in seen]
    assert noise not in messages and "a real problem" in messages


def test_every_compared_model_has_a_price():
    for model in run_eval.COMPARED_MODELS.split(","):
        assert price_of(model) is not None, model
    assert price_of("gpt-4o-mini-2024-07-18") == price_of("gpt-4o-mini")
    assert price_of("some-unknown-model") is None


def test_the_repeated_part_of_a_prompt_costs_less():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert cost_usd("gpt-4o-mini", usage) == pytest.approx((0.15, 0.60))
    cached = {**usage, "input_token_details": {"cache_read": 1_000_000}}
    assert cost_usd("gpt-4o-mini", cached) == pytest.approx((0.075, 0.60))
    assert cost_usd("some-unknown-model", usage) is None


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


def test_judge_sees_the_ticket_preview_the_user_sees():
    """Only "I will create the following ticket" reached the judge, so it missed the details."""
    graph = build_graph(llm=FakeChatModel())
    result = run_query(
        "Create a ticket: the login page crashes on Safari", str(uuid.uuid4()), graph=graph
    )
    shown = run_eval.shown_answer(result)
    assert shown.startswith(result["response"])
    assert "login page crashes on Safari" in shown and "Bug" in shown
    assert run_eval.shown_answer({"response": "Hi", "pending_action": None}) == "Hi"


def test_experiments_use_a_judge_that_is_not_being_compared():
    assert run_eval.JUDGE_MODEL not in run_eval.COMPARED_MODELS.split(",")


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


def test_policies_marked_as_missing_are_really_missing():
    """Both topics are in the Benefits FAQ, so a right answer was counted as a made-up one."""
    rows = improve_router.load_jsonl(improve_router.TESTSET)
    missing = " ".join(r["query"].lower() for r in rows if r["type"] == "nonexistent_policy")
    assert "gym" not in missing and "bảo hiểm" not in missing


# --------------------------------------------------------------------- improve
ROWS = [{"query": q, "expected_route": "rag", "type": "easy"} for q in ("a", "b", "c", "d")]


@pytest.fixture
def improve(monkeypatch, tmp_path):
    """Run ``improve`` with scripted candidates: each one is the set of questions it gets right."""

    def run(*candidates: set[str], attempts: int = 3) -> tuple[list[dict], list[str]]:
        calls: list[dict] = []
        right = {"local-v1": {"a", "b", "c"}}
        texts = iter(range(len(candidates)))

        def write(current, failures, keep, writer):  # noqa: ARG001
            number = next(texts)
            right["local-v2"] = candidates[number]
            calls.append({"failures": [c["query"] for c in failures], "keep": keep})
            return f"prompt {number}"

        def score(rows, prompt, workers=8):  # noqa: ARG001
            known = right[prompt.version]
            predictions = [{**r, "predicted": "", "correct": r["query"] in known} for r in rows]
            accuracy = sum(p["correct"] for p in predictions) / len(predictions)
            return {
                "prompt_version": prompt.version,
                "n": len(rows),
                "accuracy": accuracy,
                "accuracy_by_type": {},
                "median_latency_s": 0.0,
                "predictions": predictions,
            }

        labelled = [
            {"query": "x", "predicted": "general", "expected_route": "rag"},
            {"query": "y", "predicted": "rag", "expected_route": "rag"},
        ]
        monkeypatch.setattr(improve_router, "load_jsonl", lambda path: ROWS)  # noqa: ARG005
        monkeypatch.setattr(improve_router, "labelled_failures", lambda use_langfuse: labelled)  # noqa: ARG005
        monkeypatch.setattr(improve_router, "generate_candidate", write)
        monkeypatch.setattr(improve_router, "evaluate", score)
        monkeypatch.setattr(improve_router, "RESULTS_DIR", tmp_path / "results")
        monkeypatch.setattr(improve_router, "PROMPTS_DIR", tmp_path)
        args = ["improve", "--attempts", str(attempts)]
        improve_router.main(args)
        return calls, [p.read_text(encoding="utf-8") for p in tmp_path.glob("router_v2.txt")]

    return run


def test_improve_keeps_the_candidate_that_fixes_most_and_breaks_nothing(openai_provider, improve):
    breaks_c, fixes_x, fixes_nothing = (
        {"a", "b", "d", "x"},
        {"a", "b", "c", "x"},
        {"a", "b", "c", "d"},
    )
    _, saved = improve(breaks_c, fixes_x, fixes_nothing)
    assert saved == ["prompt 1\n"]


def test_improve_saves_nothing_when_every_candidate_breaks_a_question(openai_provider, improve):
    calls, saved = improve({"a", "b", "d"}, {"b", "c", "d"}, attempts=2)
    assert len(calls) == 2 and saved == []


def test_prompt_writer_learns_only_from_wrong_routes_and_the_dev_half(openai_provider, improve):
    calls, _ = improve({"a", "b", "c", "d"}, attempts=1)
    assert calls[0]["failures"] == ["x"]  # "y" was disliked, but it went to the right agent
    assert [p["query"] for p in calls[0]["keep"]] == ["a", "c"]  # "b" and "d" stay unseen


def test_prompt_writer_sees_what_must_not_change(monkeypatch):
    asked: dict = {}

    class Writer(FakeChatModel):
        def _answer(self, messages):
            asked["text"] = str(messages[-1].content)
            return "new prompt"

    monkeypatch.setattr(
        improve_router, "get_chat_model", lambda name="": asked.update(model=name) or Writer()
    )
    text = improve_router.generate_candidate(
        read_local_router_prompt("v1"),
        [{"query": "How do I tag a release?", "expected_route": "rag", "predicted": "general"}],
        [{"query": "What is a git tag?", "expected_route": "general"}],
        "some-writer",
    )
    wrong, right = asked["text"].split("QUESTIONS IT GETS RIGHT")
    assert text == "new prompt" and asked["model"] == "some-writer"
    assert "How do I tag a release?" in wrong and "What is a git tag?" in right


def test_improve_refuses_to_run_on_the_offline_model(improve):
    """The canned answer would pass the gate and be saved as the new router prompt."""
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        improve({"a", "b", "c", "d"})
