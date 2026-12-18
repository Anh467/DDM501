"""Admin dashboard data: cost per route, 👍/👎 ratio, router accuracy per prompt version (FR-26).

Owner: Nhật Anh (N9). Reads the Langfuse public API (the same numbers as the Langfuse UI at
localhost:3000) and the experiment files in ``eval/results/``. Aggregation functions take
plain dicts so they can be tested without Langfuse.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

from app import observability
from app.config import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
MAX_PAGES = 10


def turn_seconds(metadata: dict[str, Any], latency: float) -> float:
    """Processing time of a turn, without the time a person took to approve it.

    Langfuse measures from the first to the last span, so a Jira change confirmed after five
    minutes would count as a five-minute answer. The backend therefore times each run itself.
    """
    runs = [metadata[k] for k in ("run_seconds", "resume_seconds") if metadata.get(k) is not None]
    return float(sum(runs)) if runs else latency


def fetch_turns(days: int = 7) -> list[dict[str, Any]]:
    """Return recent DevMate traces as dicts: id, route, cost, latency, prompt_version."""
    client = observability.get_client()
    if client is None:
        return []
    since = datetime.now(UTC) - timedelta(days=days)
    turns: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        response = client.fetch_traces(tags="devmate", from_timestamp=since, page=page, limit=100)
        for trace in response.data:
            meta = trace.metadata if isinstance(trace.metadata, dict) else {}
            turns.append(
                {
                    "id": trace.id,
                    "route": meta.get("route_taken", "unknown"),
                    "cost": float(getattr(trace, "total_cost", 0.0) or 0.0),
                    "latency": turn_seconds(meta, float(getattr(trace, "latency", 0.0) or 0.0)),
                    "prompt_version": meta.get("router_prompt_version", "unknown"),
                }
            )
        if page >= response.meta.total_pages:
            break
    return turns


def fetch_feedback(days: int = 7) -> list[dict[str, Any]]:
    """Return recent ``helpfulness`` scores as dicts: trace_id, value."""
    client = observability.get_client()
    if client is None:
        return []
    since = datetime.now(UTC) - timedelta(days=days)
    scores: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        response = client.api.score.get(
            name=observability.FEEDBACK_SCORE, from_timestamp=since, page=page, limit=100
        )
        scores += [{"trace_id": s.trace_id, "value": float(s.value)} for s in response.data]
        if page >= response.meta.total_pages:
            break
    return scores


def cost_by_route(turns: list[dict[str, Any]]) -> list[list[Any]]:
    """Rows ``[route, queries, total USD, avg USD/query, avg latency s]``."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in turns:
        groups[turn["route"]].append(turn)
    rows = []
    for route, items in sorted(groups.items()):
        total = sum(t["cost"] for t in items)
        rows.append(
            [
                route,
                len(items),
                round(total, 6),
                round(total / len(items), 6),
                round(sum(t["latency"] for t in items) / len(items), 2),
            ]
        )
    return rows


def feedback_summary(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Count 👍 (1.0) and 👎 (0.0) and the share of 👍."""
    up = sum(1 for s in scores if s["value"] >= 0.5)
    down = len(scores) - up
    return {"up": up, "down": down, "up_ratio": round(up / len(scores), 3) if scores else None}


def satisfaction_by_prompt(
    turns: list[dict[str, Any]], scores: list[dict[str, Any]]
) -> list[list[Any]]:
    """Rows ``[prompt_version, rated turns, 👍 ratio]`` from live feedback."""
    version_of = {t["id"]: t["prompt_version"] for t in turns}
    groups: dict[str, list[float]] = defaultdict(list)
    for score in scores:
        if score["trace_id"] in version_of:
            groups[version_of[score["trace_id"]]].append(score["value"])
    return [
        [version, len(values), round(sum(v >= 0.5 for v in values) / len(values), 3)]
        for version, values in sorted(groups.items())
    ]


def router_accuracy_from_results() -> list[list[Any]]:
    """Rows ``[prompt_version, accuracy, questions, file]`` from offline evaluations."""
    rows = []
    for path in sorted(RESULTS_DIR.glob("router_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows.append([data.get("prompt_version"), data.get("accuracy"), data.get("n"), path.name])
    return rows


def build_dashboard(days: int = 7) -> dict[str, Any]:
    """Collect everything the Admin tab shows; never raises."""
    try:
        turns, scores = fetch_turns(days), fetch_feedback(days)
        error = None if observability.get_client() else "Langfuse chưa được cấu hình (.env)."
    except Exception as exc:  # noqa: BLE001
        turns, scores, error = [], [], f"Không đọc được Langfuse: {exc}"
    return {
        "error": error,
        "turns": len(turns),
        "cost_by_route": cost_by_route(turns),
        "feedback": feedback_summary(scores),
        "satisfaction_by_prompt": satisfaction_by_prompt(turns, scores),
        "router_accuracy": router_accuracy_from_results(),
    }
