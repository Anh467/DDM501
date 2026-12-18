"""Admin dashboard aggregation tests (FR-26)."""

from __future__ import annotations

from app import dashboard

TURNS = [
    {"id": "a", "route": "rag", "cost": 0.0004, "latency": 2.0, "prompt_version": "langfuse-v1"},
    {"id": "b", "route": "rag", "cost": 0.0002, "latency": 4.0, "prompt_version": "langfuse-v2"},
    {
        "id": "c",
        "route": "general",
        "cost": 0.0001,
        "latency": 1.0,
        "prompt_version": "langfuse-v1",
    },
]
SCORES = [
    {"trace_id": "a", "value": 1.0},
    {"trace_id": "b", "value": 0.0},
    {"trace_id": "c", "value": 1.0},
]


def test_cost_by_route():
    rows = {r[0]: r for r in dashboard.cost_by_route(TURNS)}
    assert rows["rag"][1] == 2 and rows["rag"][3] == 0.0003 and rows["rag"][4] == 3.0
    assert rows["general"][1] == 1


def test_feedback_summary():
    assert dashboard.feedback_summary(SCORES) == {"up": 2, "down": 1, "up_ratio": 0.667}
    assert dashboard.feedback_summary([])["up_ratio"] is None


def test_satisfaction_by_prompt():
    rows = {r[0]: r for r in dashboard.satisfaction_by_prompt(TURNS, SCORES)}
    assert rows["langfuse-v1"] == ["langfuse-v1", 2, 1.0]
    assert rows["langfuse-v2"] == ["langfuse-v2", 1, 0.0]


def test_dashboard_without_langfuse_does_not_crash():
    data = dashboard.build_dashboard(7)
    assert data["error"] and data["turns"] == 0


def test_latency_leaves_out_the_time_a_person_takes_to_approve():
    approved = {"run_seconds": 1.5, "resume_seconds": 0.5}
    assert dashboard.turn_seconds(approved, 300.0) == 2.0
    assert dashboard.turn_seconds({}, 3.0) == 3.0  # traces written by older versions
