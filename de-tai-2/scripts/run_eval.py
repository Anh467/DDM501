"""Run experiments E1-E4 of the requirements (section 7.3) and write eval/results/.

Owner: Nhật Anh (N7).

    python scripts/run_eval.py                         # all experiments, full test set
    python scripts/run_eval.py --only E1,E2 --limit 30 # subset, first 30 questions
    python scripts/run_eval.py --models gpt-4o-mini,gpt-6-luna   # models compared in E4

E1  keyword router vs LLM router v1: accuracy, latency, cost
E2  plain RAG vs Corrective RAG: faithfulness, correct refusals on non-existent policies
E3  router v1 vs v2 (after the feedback loop): accuracy, regressions, fixes
E4  cost and quality per route and per model

Without OPENAI_API_KEY everything runs with the offline fake model (costs are 0, numbers only
prove the pipeline works). Expected values in the spec are hypotheses: report what you get.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.callbacks import UsageMetadataCallbackHandler  # noqa: E402

from app.config import PROJECT_ROOT, get_settings  # noqa: E402
from app.graph import build_graph, run_query  # noqa: E402
from app.judge import judge_faithfulness, judge_helpfulness  # noqa: E402
from app.llm import get_chat_model  # noqa: E402
from app.prompts import PROMPTS_DIR, read_local_router_prompt  # noqa: E402
from app.router import classify, keyword_classify  # noqa: E402
from scripts.improve_router import TESTSET, load_jsonl, save_result  # noqa: E402

# USD per 1M tokens (input, output), from the OpenAI pricing page on 2026-12-18.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-6-luna": (0.10, 0.50),
}
# OpenAI stops gpt-4o-mini on 2027-01-14 and names gpt-6-luna as its replacement.
COMPARED_MODELS = "gpt-4o-mini,gpt-6-luna"
# Not one of the compared models: gpt-4o-mini judged its own answers, and gave 0 to the right
# answer of "What is 15% of 240?". This one was right on 19 of 19 answers with a known verdict.
JUDGE_MODEL = "gpt-5.4-mini"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def price_of(model: str) -> tuple[float, float] | None:
    """Return the price of a model; dated names like ``gpt-4o-mini-2024-07-18`` work too."""
    key = next((k for k in sorted(PRICES, key=len, reverse=True) if model.startswith(k)), None)
    return PRICES[key] if key else None


def usage_cost(handler: UsageMetadataCallbackHandler) -> float:
    """Convert token usage recorded by a callback into USD."""
    total = 0.0
    for model, usage in handler.usage_metadata.items():
        price = price_of(model)
        if price is None:
            continue
        price_in, price_out = price
        total += usage.get("input_tokens", 0) * price_in / 1e6
        total += usage.get("output_tokens", 0) * price_out / 1e6
    return total


def _median(values: list[float]) -> float:
    return round(statistics.median(values), 3) if values else 0.0


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def mean_usd(costs: list[float]) -> float:
    """Average cost in USD. A router call costs about 0.0001 USD, so keep eight decimals."""
    return round(statistics.fmean(costs), 8) if costs else 0.0


def sample_per_route(rows: list[dict[str, Any]], per_route: int) -> list[dict[str, Any]]:
    """Return the first ``per_route`` questions of every route, so each route is measured."""
    taken: Counter[str] = Counter()
    sample = []
    for row in rows:
        if taken[row["expected_route"]] < per_route:
            taken[row["expected_route"]] += 1
            sample.append(row)
    return sample


def context_used(graph: Any, session_id: str) -> str:
    """Return the retrieved text the last answer of a session was based on, for the judge."""
    state = graph.get_state({"configurable": {"thread_id": session_id}}).values
    return state.get("context") or "(no relevant context: the correct answer is a refusal)"


def shown_answer(result: dict[str, Any]) -> str:
    """The answer as the user sees it: with the preview card of a change waiting for approval."""
    card = result.get("pending_action") or {}
    fields = ("summary", "issue_type", "description", "estimate_days", "story_points", "changes")
    lines = [f"{name}: {card[name]}" for name in fields if card.get(name)]
    return result["response"] + ("\n\nPreview card:\n" + "\n".join(lines) if lines else "")


# --------------------------------------------------------------------------- E1
def experiment_e1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Keyword router vs LLM router v1."""
    llm, prompt = get_chat_model(), read_local_router_prompt("v1")
    out: dict[str, Any] = {}
    for name in ("keyword", "llm_v1"):
        correct, latencies, costs = [], [], []
        for row in rows:
            handler = UsageMetadataCallbackHandler()
            start = time.perf_counter()
            if name == "keyword":
                decision = keyword_classify(row["query"])
            else:
                decision = classify(
                    row["query"], llm=llm, prompt=prompt, config={"callbacks": [handler]}
                )
            latencies.append(time.perf_counter() - start)
            costs.append(usage_cost(handler))
            correct.append(decision.route == row["expected_route"])
        by_type: dict[str, list[bool]] = defaultdict(list)
        for row, ok in zip(rows, correct, strict=True):
            by_type[row["type"]].append(ok)
        out[name] = {
            "accuracy": _mean([float(c) for c in correct]),
            "accuracy_by_type": {t: _mean([float(v) for v in vs]) for t, vs in by_type.items()},
            "median_latency_s": _median(latencies),
            "avg_cost_usd": mean_usd(costs),
        }
    return out


# --------------------------------------------------------------------------- E2
def experiment_e2(rows: list[dict[str, Any]], judge: str = JUDGE_MODEL) -> dict[str, Any]:
    """Plain RAG vs Corrective RAG on the questions that expect the RAG route."""
    rag_rows = [r for r in rows if r["expected_route"] == "rag"]
    model, judge_llm = get_chat_model(), get_chat_model(judge)
    out: dict[str, Any] = {}
    for name, corrective in (("plain_rag", False), ("corrective_rag", True)):
        graph = build_graph(llm=model, corrective=corrective)
        faith, refusals_ok, false_refusals, latencies, retries, costs = [], [], [], [], [], []
        answered_nonexistent = []
        for row in rag_rows:
            handler = UsageMetadataCallbackHandler()
            start = time.perf_counter()
            session = str(uuid.uuid4())
            result = run_query(
                row["query"], session, role="manager", callbacks=[handler], graph=graph
            )
            latencies.append(time.perf_counter() - start)
            costs.append(usage_cost(handler))
            if result["route"] != "rag" or result["needs_clarification"]:
                continue
            retries.append(result["retry_count"])
            refused = not result["sources"]
            if row["type"] == "nonexistent_policy":
                refusals_ok.append(float(refused))
                if not refused:
                    answered_nonexistent.append(row["query"])
            else:
                false_refusals.append(float(refused))
            score = judge_faithfulness(
                row["query"], context_used(graph, session), result["response"], llm=judge_llm
            )
            faith.append(score.score)
        out[name] = {
            "questions": len(rag_rows),
            "faithfulness_avg": _mean(faith),
            "correct_refusal_rate_nonexistent": _mean(refusals_ok),
            "answered_nonexistent": answered_nonexistent,
            "false_refusal_rate_existing": _mean(false_refusals),
            "avg_retries": _mean([float(r) for r in retries]),
            "median_latency_s": _median(latencies),
            "avg_cost_usd": mean_usd(costs),
        }
    return out


# --------------------------------------------------------------------------- E3
def experiment_e3(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Router v1 vs v2 on the same questions."""
    if not (PROMPTS_DIR / "router_v2.txt").exists():
        return {"skipped": "prompts/router_v2.txt does not exist; run improve_router.py improve"}
    llm = get_chat_model()
    predictions = {}
    for version in ("v1", "v2"):
        prompt = read_local_router_prompt(version)
        predictions[version] = [
            classify(r["query"], llm=llm, prompt=prompt).route == r["expected_route"] for r in rows
        ]
    v1, v2 = predictions["v1"], predictions["v2"]
    return {
        "accuracy_v1": _mean([float(x) for x in v1]),
        "accuracy_v2": _mean([float(x) for x in v2]),
        "regressions": [r["query"] for r, a, b in zip(rows, v1, v2, strict=True) if a and not b],
        "fixes": [r["query"] for r, a, b in zip(rows, v1, v2, strict=True) if b and not a],
    }


# --------------------------------------------------------------------------- E4
def experiment_e4(
    rows: list[dict[str, Any]], models: list[str], judge: str = JUDGE_MODEL
) -> dict[str, Any]:
    """USD per query and answer quality per route and per model."""
    judge_llm = get_chat_model(judge)
    table: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for model_name in models:
        graph = build_graph(llm=get_chat_model(model_name))
        for row in rows:
            handler = UsageMetadataCallbackHandler()
            start = time.perf_counter()
            session = str(uuid.uuid4())
            result = run_query(
                row["query"], session, role="manager", callbacks=[handler], graph=graph
            )
            latency = time.perf_counter() - start
            if result["route"] == "rag":
                quality = judge_faithfulness(
                    row["query"], context_used(graph, session), result["response"], llm=judge_llm
                ).score
            else:
                quality = judge_helpfulness(row["query"], shown_answer(result), llm=judge_llm).score
            key = f"{model_name} / {result['route']}"
            table[key]["cost"].append(usage_cost(handler))
            table[key]["quality"].append(quality)
            table[key]["latency"].append(latency)
    return {
        key: {
            "n": len(v["cost"]),
            "avg_cost_usd": mean_usd(v["cost"]),
            "avg_quality": _mean(v["quality"]),
            "median_latency_s": _median(v["latency"]),
        }
        for key, v in sorted(table.items())
    }


# --------------------------------------------------------------------------- report
def to_markdown(results: dict[str, Any], meta: dict[str, Any]) -> str:
    """Render the results as a Markdown report."""
    lines = [
        f"# DevMate experiments – {meta['date']}",
        "",
        f"Provider: `{meta['provider']}`, model `{meta['model']}`, judge `{meta['judge']}`, "
        f"{meta['n']} questions.",
        "",
    ]
    for name, data in results.items():
        lines += [f"## {name}", ""]
        if "skipped" in data:
            lines += [f"Skipped: {data['skipped']}", ""]
            continue
        rows = {k: v for k, v in data.items() if isinstance(v, dict)}
        if rows:
            columns = sorted({c for v in rows.values() for c in v if not isinstance(v[c], dict)})
            lines += [
                "| variant | " + " | ".join(columns) + " |",
                "|---" * (len(columns) + 1) + "|",
            ]
            for variant, values in rows.items():
                lines.append(
                    f"| {variant} | " + " | ".join(str(values.get(c, "")) for c in columns) + " |"
                )
        flat = {k: v for k, v in data.items() if not isinstance(v, dict)}
        for key, value in flat.items():
            shown = value if not isinstance(value, list) else f"{len(value)}: {value[:5]}"
            lines.append(f"- **{key}**: {shown}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Parse arguments, run the experiments, save JSON and Markdown."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--only", default="E1,E2,E3,E4", help="comma-separated experiments")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N questions")
    parser.add_argument("--models", default=COMPARED_MODELS, help="models for E4")
    parser.add_argument("--judge", default=JUDGE_MODEL, help="model that scores E2 and E4")
    args = parser.parse_args()

    rows = load_jsonl(TESTSET)
    if args.limit:
        rows = rows[: args.limit]
    wanted = {e.strip().upper() for e in args.only.split(",")}
    settings = get_settings()
    results: dict[str, Any] = {}
    runners = {
        "E1": lambda: experiment_e1(rows),
        "E2": lambda: experiment_e2(rows, args.judge),
        "E3": lambda: experiment_e3(rows),
        "E4": lambda: experiment_e4(
            sample_per_route(rows, 10), [m.strip() for m in args.models.split(",")], args.judge
        ),
    }
    for name, runner in runners.items():
        if name in wanted:
            print(f"running {name}…", flush=True)
            results[name] = runner()
            print(f"  saved {save_result(name, results[name])}")
    meta = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "provider": settings.llm_provider,
        "model": settings.model_name,
        "judge": args.judge,
        "n": len(rows),
    }
    report = RESULTS_DIR / f"summary_{datetime.now():%Y%m%d_%H%M%S}.md"
    report.write_text(to_markdown(results, meta), encoding="utf-8")
    print(f"report: {report}")


if __name__ == "__main__":
    main()
