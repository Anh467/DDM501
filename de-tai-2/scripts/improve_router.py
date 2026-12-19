"""Self-improvement loop of the router (FR-14) and Prompt Management (FR-15).

Owner: Bảo (B7).

Sub-commands::

    python scripts/improve_router.py eval --version v1          # accuracy of one prompt
    python scripts/improve_router.py eval --keyword             # keyword baseline (E1)
    python scripts/improve_router.py eval --version v2 --testset eval/router_fresh.jsonl
    python scripts/improve_router.py push --version v1          # upload prompt to Langfuse
    python scripts/improve_router.py collect                    # bad traces -> failure_cases
    python scripts/improve_router.py improve [--push]           # build v2, regression gate

Loop: 👎 feedback, a low ``faithfulness`` judge score or a low ``route_confidence`` puts the
query into the Langfuse dataset ``failure_cases`` (``collect``). A person fills
``expected_output = {"route": "rag" | "general" | "action"}`` in the Langfuse UI (or in
``eval/failure_cases.jsonl``). ``improve`` asks a stronger model for a v2 prompt that fixes these
cases and keeps the questions v1 already routes correctly, evaluates v1 and v2 on
``eval/router_testset.jsonl`` and only accepts v2 when it is at least as accurate AND does not
break any question v1 answered correctly. It writes ``--attempts`` candidates and, of those that
pass this gate, keeps the one that fixes the most failure cases. Accepted prompts are
saved as ``prompts/router_v2.txt`` and, with ``--push``, published to Langfuse with label
``production``, so the backend picks them up without a redeploy; the version is tagged on
every trace.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from app.config import PROJECT_ROOT, get_settings  # noqa: E402
from app.llm import get_chat_model  # noqa: E402
from app.prompts import PROMPTS_DIR, RouterPrompt, read_local_router_prompt  # noqa: E402
from app.router import classify, keyword_classify  # noqa: E402

TESTSET = PROJECT_ROOT / "eval" / "router_testset.jsonl"
FAILURES_FILE = PROJECT_ROOT / "eval" / "failure_cases.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
DATASET_NAME = "failure_cases"
# Writes the new prompt, once per improvement (about 0.02 USD). The router itself stays on
# MODEL_NAME: gpt-4o-mini follows a good prompt well, but when it has to write one it fixes some
# questions and breaks others.
PROMPT_WRITER = "gpt-6-sol"

META_PROMPT = """You improve the system prompt of an LLM router for DevMate, the internal assistant
of Tekora Software. The router outputs route "rag" (answer must come from Tekora's internal
knowledge: handbook policies, internal processes, conventions, runbooks, HR, equipment,
compensation, internal documents, Confluence pages, status of Jira tickets), "action" (create a
Jira ticket, estimate effort, write the weekly report) or "general" (greetings, general
programming, maths, general knowledge, follow-ups).

Below are the current prompt, the questions it gets wrong and questions it gets right. Each question
names its correct route, and that label is always right.
Write an improved prompt that:
- keeps every rule and example of the current prompt that is still correct,
- adds rules and a few short examples that generalise the mistakes (do not just list them all),
- sends every question in both lists to its correct route: no rule or example may say otherwise,
- keeps asking for route, confidence (0-1, below 0.6 only when truly ambiguous) and reason.
Return ONLY the new prompt text, without the two lists."""


# --------------------------------------------------------------------------- data
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file (missing file -> empty list)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _langfuse():  # noqa: ANN202
    settings = get_settings()
    if not settings.langfuse_enabled:
        raise SystemExit("LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not set in .env")
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def labelled_failures(use_langfuse: bool = True) -> list[dict[str, Any]]:
    """Return failure cases that have a human label, from Langfuse and the local file."""
    cases = [
        {
            "query": c["query"],
            "predicted": c.get("route_taken"),
            "expected_route": c["expected_route"],
            "origin": "local",
        }
        for c in load_jsonl(FAILURES_FILE)
        if c.get("expected_route") in ("rag", "general", "action")
    ]
    if use_langfuse and get_settings().langfuse_enabled:
        try:
            for item in _langfuse().get_dataset(DATASET_NAME).items:
                expected = (item.expected_output or {}).get("route")
                query = (item.input or {}).get("query")
                if query and expected in ("rag", "general", "action"):
                    taken = (item.metadata or {}).get("route_taken")
                    cases.append(
                        {
                            "query": query,
                            "predicted": taken,
                            "expected_route": expected,
                            "origin": "langfuse",
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] cannot read Langfuse dataset {DATASET_NAME}: {exc}")
    unique = {c["query"]: c for c in cases}
    return list(unique.values())


# --------------------------------------------------------------------------- evaluation
def evaluate(
    rows: list[dict[str, Any]], prompt: RouterPrompt | None, workers: int = 8
) -> dict[str, Any]:
    """Classify every row and compute accuracy, per-type accuracy and latency.

    Args:
        rows: Items with ``query`` and ``expected_route``.
        prompt: Router prompt to test; None means the keyword baseline.
        workers: Parallel requests.

    Returns:
        Summary plus the per-question predictions.
    """
    llm = get_chat_model() if prompt else None

    def run(row: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        try:
            if prompt is None:
                decision = keyword_classify(row["query"])
            else:
                decision = classify(row["query"], llm=llm, prompt=prompt)
            predicted, confidence = decision.route, decision.confidence
        except Exception as exc:  # noqa: BLE001
            predicted, confidence = f"error: {exc}", 0.0
        return {
            **row,
            "predicted": predicted,
            "confidence": confidence,
            "correct": predicted == row["expected_route"],
            "latency_s": round(time.perf_counter() - start, 3),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        predictions = list(pool.map(run, rows))
    by_type: dict[str, list[bool]] = defaultdict(list)
    for p in predictions:
        by_type[p.get("type", "unknown")].append(p["correct"])
    latencies = sorted(p["latency_s"] for p in predictions)
    return {
        "prompt_version": prompt.version if prompt else "keyword",
        "n": len(predictions),
        "accuracy": round(sum(p["correct"] for p in predictions) / max(1, len(predictions)), 4),
        "accuracy_by_type": {t: round(sum(v) / len(v), 4) for t, v in sorted(by_type.items())},
        "median_latency_s": latencies[len(latencies) // 2] if latencies else 0.0,
        "predictions": predictions,
    }


def dev_queries(testset: list[dict[str, Any]]) -> set[str]:
    """Questions the prompt writer may see: the even half. The odd half stays unseen."""
    return {row["query"] for index, row in enumerate(testset) if index % 2 == 0}


def held_out_accuracy(predictions: list[dict[str, Any]], testset: list[dict[str, Any]]) -> float:
    """Accuracy on the questions the model never saw while it was writing the new prompt."""
    dev = dev_queries(testset)
    unseen = [p["correct"] for p in predictions if p["query"] not in dev]
    return round(sum(unseen) / max(1, len(unseen)), 4)


def save_result(name: str, payload: dict[str, Any]) -> Path:
    """Write a result JSON into eval/results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _print_summary(result: dict[str, Any]) -> None:
    print(
        f"{result['prompt_version']}: accuracy={result['accuracy']:.2%} on {result['n']} "
        f"questions, median latency {result['median_latency_s']}s"
    )
    for kind, acc in result["accuracy_by_type"].items():
        print(f"   {kind:<20} {acc:.2%}")


# --------------------------------------------------------------------------- commands
def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluate one router prompt version (or the keyword baseline) on a question file."""
    rows = load_jsonl(args.testset)
    if not rows:
        raise SystemExit(f"No questions in {args.testset}")
    prompt = None if args.keyword else read_local_router_prompt(args.version)
    result = evaluate(rows, prompt)
    _print_summary(result)
    # the Admin tab shows the newest router_*.json, so only the main test set writes one
    main_set = args.testset.resolve() == TESTSET.resolve()
    name = "router" if main_set else args.testset.stem.removeprefix("router_")
    print("saved", save_result(f"{name}_{result['prompt_version']}", result))


def cmd_push(args: argparse.Namespace) -> None:
    """Publish a local prompt file to Langfuse Prompt Management with label production."""
    prompt = read_local_router_prompt(args.version)
    client = _langfuse()
    created = client.create_prompt(
        name=get_settings().router_prompt_name,
        prompt=prompt.text,
        labels=["production"] if not args.no_production else [],
        config={"source_file": f"prompts/router_{args.version}.txt"},
    )
    client.flush()
    print(f"pushed {prompt.version} as Langfuse version {created.version}")


def cmd_collect(args: argparse.Namespace) -> None:
    """Copy bad traces into the Langfuse dataset ``failure_cases`` and eval/failure_cases.jsonl.

    A trace is bad when it has ``helpfulness = 0``, ``faithfulness < 0.5`` or metadata
    ``route_confidence < threshold``.
    """
    client = _langfuse()
    since = datetime.now(UTC) - timedelta(days=args.days)
    threshold = get_settings().router_confidence_threshold
    reasons: dict[str, str] = {}

    for name, op, value in (("helpfulness", "=", 0.0), ("faithfulness", "<", 0.5)):
        page = 1
        while True:
            scores = client.api.score.get(
                name=name, operator=op, value=value, from_timestamp=since, page=page, limit=100
            )
            for score in scores.data:
                reasons.setdefault(score.trace_id, f"{name} {op} {value}")
            if page >= scores.meta.total_pages:
                break
            page += 1

    page = 1
    while True:
        traces = client.fetch_traces(from_timestamp=since, page=page, limit=100, tags="devmate")
        for trace in traces.data:
            confidence = (trace.metadata or {}).get("route_confidence")
            if isinstance(confidence, (int, float)) and confidence < threshold:
                reasons.setdefault(trace.id, f"route_confidence {confidence} < {threshold}")
        if page >= traces.meta.total_pages:
            break
        page += 1

    try:  # creating an existing dataset is an upsert in v2, but never fail on it
        client.create_dataset(name=DATASET_NAME, description="Router/RAG failures to relabel")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] create_dataset: {exc}")
    existing = {c["trace_id"] for c in load_jsonl(FAILURES_FILE) if c.get("trace_id")}
    added = 0
    with FAILURES_FILE.open("a", encoding="utf-8") as handle:
        for trace_id, reason in reasons.items():
            if trace_id in existing:
                continue
            trace = client.fetch_trace(trace_id).data
            query = (trace.input or {}).get("query") if isinstance(trace.input, dict) else None
            if not query:
                continue
            route = (trace.metadata or {}).get("route_taken")
            client.create_dataset_item(
                dataset_name=DATASET_NAME,
                input={"query": query},
                metadata={"trace_id": trace_id, "reason": reason, "route_taken": route},
                source_trace_id=trace_id,
            )
            record = {
                "query": query,
                "route_taken": route,
                "expected_route": "",
                "reason": reason,
                "trace_id": trace_id,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            added += 1
    client.flush()
    print(f"{added} new failure cases. Label expected_route in Langfuse or {FAILURES_FILE}.")


def describe_failure(case: dict[str, Any]) -> str:
    """One line about a failure for the LLM that writes the next prompt.

    It names the correct route and the wrong one: a bare ``question -> general`` in a list of
    misrouted questions was read as "wrongly sent to general", and the label was learnt backwards.
    """
    expected, taken = case["expected_route"], case.get("predicted")
    wrong = f', wrongly sent to "{taken}"' if taken and taken != expected else ""
    return f'- "{case["query"]}" (correct route: "{expected}"{wrong})'


def generate_candidate(
    current: RouterPrompt,
    failures: list[dict[str, Any]],
    keep: list[dict[str, Any]],
    writer: str,
) -> str:
    """Ask a model for a better router prompt.

    Args:
        current: Prompt to improve.
        failures: Labelled questions it sends to the wrong agent.
        keep: Questions it routes correctly. Without them the writer generalises the failures too
            far and breaks their look-alikes.
        writer: Model that writes the prompt.

    Returns:
        The text of the new prompt.
    """
    wrong = "\n".join(describe_failure(c) for c in failures)
    right = "\n".join(f'- "{c["query"]}" (correct route: "{c["expected_route"]}")' for c in keep)
    messages = [
        SystemMessage(content=META_PROMPT),
        HumanMessage(
            content=f"CURRENT PROMPT:\n{current.text}\n\nQUESTIONS IT GETS WRONG:\n{wrong}\n\n"
            f"QUESTIONS IT GETS RIGHT:\n{right}"
        ),
    ]
    answer = get_chat_model(writer).invoke(messages)
    return str(answer.content).strip()


def cmd_improve(args: argparse.Namespace) -> None:
    """Write router v2 from labelled failures and accept it only if there is no regression."""
    if get_settings().llm_provider != "openai":
        raise SystemExit("improve needs the real model: set OPENAI_API_KEY in .env")
    testset = load_jsonl(TESTSET)
    current = read_local_router_prompt(args.base)
    baseline = evaluate(testset, current)
    _print_summary(baseline)

    # A dislike can also be about the wording: only a wrong route is something to learn here.
    labelled = labelled_failures(use_langfuse=not args.offline)
    failures = [c for c in labelled if c["predicted"] != c["expected_route"]]
    # The writer sees the even half of the test set. The odd half stays unseen, so its accuracy
    # is a fair check.
    dev = dev_queries(testset)
    seen = [p for p in baseline["predictions"] if p["query"] in dev]
    keep = [p for p in seen if p["correct"]]
    if args.mine_testset:  # no user feedback yet: learn from the errors of the base prompt
        failures += [p for p in seen if not p["correct"]]
    if not failures:
        raise SystemExit(
            "No labelled failure cases. Run `collect`, label them, or use --mine-testset."
        )
    print(f"{len(failures)} labelled failure cases used to write the candidates")

    base_right = {p["query"] for p in baseline["predictions"] if p["correct"]}
    trials: list[dict[str, Any]] = []
    for attempt in range(1, args.attempts + 1):
        text = generate_candidate(current, failures, keep, args.writer)
        candidate = RouterPrompt(text=text, version=f"local-{args.target}")
        result = evaluate(testset, candidate)
        regressions = [
            p["query"]
            for p in result["predictions"]
            if not p["correct"] and p["query"] in base_right
        ]
        trial = {
            "passed": result["accuracy"] >= baseline["accuracy"] and not regressions,
            "fixed": evaluate(failures, candidate)["accuracy"],
            "accuracy": result["accuracy"],
            "regressions": regressions,
            "candidate": candidate,
            "result": result,
        }
        trials.append(trial)
        verdict = "passed" if trial["passed"] else f"rejected, breaks {regressions}"
        print(
            f"candidate {attempt} of {args.attempts}: accuracy {trial['accuracy']:.2%}, "
            f"fixes {trial['fixed']:.0%} of the failure cases, {verdict}"
        )

    best = max(trials, key=lambda x: (x["passed"], x["fixed"], x["accuracy"]))
    candidate, result = best["candidate"], best["result"]
    _print_summary(result)
    held_out = {
        name: held_out_accuracy(run["predictions"], testset)
        for name, run in (("base", baseline), ("candidate", result))
    }
    print(f"held-out half: base {held_out['base']:.2%}, candidate {held_out['candidate']:.2%}")
    report = {
        "base": current.version,
        "candidate": candidate.version,
        "accuracy_base": baseline["accuracy"],
        "accuracy_candidate": result["accuracy"],
        "accuracy_held_out_base": held_out["base"],
        "accuracy_held_out_candidate": held_out["candidate"],
        "accuracy_on_failures": best["fixed"],
        "regressions": best["regressions"],
        "accepted": best["passed"],
        "n_failures": len(failures),
        "writer": args.writer,
        "candidates": [
            {k: x[k] for k in ("passed", "accuracy", "fixed", "regressions")} for x in trials
        ],
        "candidate_prompt": candidate.text,
        "base_predictions": baseline["predictions"],
        "candidate_predictions": result["predictions"],
    }
    print("saved", save_result(f"improve_{args.base}_to_{args.target}", report))
    save_result(f"router_{baseline['prompt_version']}", baseline)  # shown in the Admin tab
    if not best["passed"]:
        print("REJECTED: every candidate broke a question that worked before")
        return
    path = PROMPTS_DIR / f"router_{args.target}.txt"
    path.write_text(candidate.text + "\n", encoding="utf-8")
    save_result(f"router_{result['prompt_version']}", result)
    print(f"ACCEPTED: saved prompts/{path.name}. Read it before it goes live.")
    if args.push:
        cmd_push(argparse.Namespace(version=args.target, no_production=False))
    else:
        print(
            f"{args.target} is not live yet. Publish it with: "
            f"python scripts/improve_router.py push --version {args.target}"
        )


def _count(text: str) -> int:
    """Argparse type: a whole number from 1 up."""
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> None:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="evaluate a router prompt on the test set")
    p_eval.add_argument("--version", default="v1")
    p_eval.add_argument("--keyword", action="store_true", help="keyword baseline (E1)")
    p_eval.add_argument("--testset", type=Path, default=TESTSET, help="labelled questions (JSONL)")
    p_eval.set_defaults(func=cmd_eval)

    p_push = sub.add_parser("push", help="upload prompts/router_<version>.txt to Langfuse")
    p_push.add_argument("--version", default="v1")
    p_push.add_argument("--no-production", action="store_true", help="do not set the label")
    p_push.set_defaults(func=cmd_push)

    p_collect = sub.add_parser("collect", help="bad traces -> dataset failure_cases")
    p_collect.add_argument("--days", type=int, default=7)
    p_collect.set_defaults(func=cmd_collect)

    p_improve = sub.add_parser("improve", help="generate v2 and run the regression gate")
    p_improve.add_argument("--base", default="v1")
    p_improve.add_argument("--target", default="v2")
    p_improve.add_argument("--push", action="store_true", help="publish to Langfuse if accepted")
    p_improve.add_argument("--offline", action="store_true", help="ignore the Langfuse dataset")
    p_improve.add_argument(
        "--mine-testset", action="store_true", help="also learn from v1 errors on the dev half"
    )
    p_improve.add_argument("--writer", default=PROMPT_WRITER, help="model that writes the prompt")
    p_improve.add_argument(
        "--attempts", type=_count, default=5, help="candidates to write; the best one is kept"
    )
    p_improve.set_defaults(func=cmd_improve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
