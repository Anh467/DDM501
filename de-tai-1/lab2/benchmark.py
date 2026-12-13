"""Load-test the runtimes and the batched gRPC pipeline (Task 5.2).

Three experiments, results in ``reports/``:

1. **model**: every exported model (runtime x precision) at batch sizes
   1, 2, 4, 8, 16 on real 960x564 frames. Reports batch latency p50/p95,
   latency per frame and throughput (FPS).
2. **grpc**: the batched server with the selected model; the client sends
   ``DetectBatch`` requests of each batch size with real JPEG frames
   (end-to-end round trip, including encoding, network and decoding). It is
   compared with sending the same frames as concurrent single ``Detect`` calls.
3. **pipeline**: 8 virtual cameras -> BatchBuffer -> server, run with
   client-side batch size 1 and 8.

Usage::

    python benchmark.py                       # all experiments
    python benchmark.py --only model --batches 1 4 8
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import grpc
import numpy as np

from inference_service.detector_accelerated import (
    PRIORITY,
    AcceleratedDetector,
    ModelCandidate,
    discover_candidates,
    runtime_available,
)
from protos import detector_pb2, detector_pb2_grpc

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
VIDEO = ROOT / "data" / "demo" / "demo.mp4"


def load_frames(count: int = 16, width: int = 960) -> list[np.ndarray]:
    """Read ``count`` distinct frames from the demo video, resized like ingestion does."""
    capture = cv2.VideoCapture(str(VIDEO))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(count):
        capture.set(cv2.CAP_PROP_POS_FRAMES, (i * total) // count)
        ok, frame = capture.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frames.append(
            cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        )
    capture.release()
    return frames


def jpegs(frames: list[np.ndarray], quality: int = 80) -> list[bytes]:
    """Encode frames as JPEG like the ingestion service."""
    return [
        cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes() for f in frames
    ]


def percentiles(samples: list[float]) -> dict[str, float]:
    """p50/p95/mean of a list of milliseconds."""
    return {
        "p50_ms": round(float(np.percentile(samples, 50)), 1),
        "p95_ms": round(float(np.percentile(samples, 95)), 1),
        "mean_ms": round(statistics.fmean(samples), 1),
    }


def iterations(batch: int, budget_frames: int = 64, minimum: int = 6) -> int:
    """Number of timed runs: enough samples without taking forever at big batches."""
    return max(minimum, budget_frames // batch)


def bench_model(
    candidate: ModelCandidate, frames: list[np.ndarray], batches: list[int]
) -> list[dict[str, Any]]:
    """Time one model at several batch sizes (model call only, frames already decoded)."""
    detector = AcceleratedDetector(candidate, warmup=True)
    rows = []
    for batch in batches:
        inputs = (frames * (batch // len(frames) + 1))[:batch]
        detector._run(inputs, detector.conf)  # noqa: SLF001 - warm-up at this shape
        samples = []
        for _ in range(iterations(batch)):
            started = time.perf_counter()
            detector._run(inputs, detector.conf)  # noqa: SLF001
            samples.append((time.perf_counter() - started) * 1000)
        stats = percentiles(samples)
        rows.append(
            {
                "runtime": candidate.runtime,
                "precision": candidate.precision,
                "model": candidate.path.name,
                "batch": batch,
                **stats,
                "per_frame_ms": round(stats["p50_ms"] / batch, 1),
                "fps": round(batch * 1000 / stats["p50_ms"], 1),
            }
        )
        print(json.dumps(rows[-1]))
    return rows


def all_candidates() -> list[ModelCandidate]:
    """Every model present on disk that this machine can run, INT8 included."""
    found = []
    for name, runtime, precision in PRIORITY:
        path = ROOT / "models" / name
        if path.exists() and runtime_available(runtime):
            found.append(ModelCandidate(path, runtime, precision))
    return found


def bench_grpc(frames: list[np.ndarray], batches: list[int]) -> list[dict[str, Any]]:
    """End-to-end DetectBatch vs concurrent Detect through a real gRPC server."""
    from inference_service.detector_accelerated import load_best_detector
    from inference_service.server_accelerated import create_server

    detector = load_best_detector()
    server, port = create_server(detector, address="localhost:0", max_workers=16)
    server.start()
    payloads = jpegs(frames)
    rows = []
    try:
        channel = grpc.insecure_channel(
            f"localhost:{port}", options=[("grpc.max_send_message_length", 64 * 1024 * 1024)]
        )
        stub = detector_pb2_grpc.ObjectDetectorStub(channel)
        for batch in batches:
            images = (payloads * (batch // len(payloads) + 1))[:batch]
            request = detector_pb2.BatchRequest(
                frames=[
                    detector_pb2.FrameRequest(image=img, camera_id=f"cam{i % 8 + 1}")
                    for i, img in enumerate(images)
                ]
            )
            stub.DetectBatch(request, timeout=60)  # warm-up
            batched, single = [], []
            for _ in range(iterations(batch, budget_frames=48, minimum=5)):
                started = time.perf_counter()
                stub.DetectBatch(request, timeout=60)
                batched.append((time.perf_counter() - started) * 1000)
            with ThreadPoolExecutor(max_workers=batch) as pool:
                for _ in range(iterations(batch, budget_frames=48, minimum=5)):
                    started = time.perf_counter()
                    list(
                        pool.map(
                            lambda img: stub.Detect(
                                detector_pb2.FrameRequest(image=img), timeout=60
                            ),
                            images,
                        )
                    )
                    single.append((time.perf_counter() - started) * 1000)
            b, s = percentiles(batched), percentiles(single)
            rows.append(
                {
                    "model": detector.candidate.path.name,
                    "batch": batch,
                    "batch_p50_ms": b["p50_ms"],
                    "batch_p95_ms": b["p95_ms"],
                    "batch_fps": round(batch * 1000 / b["p50_ms"], 1),
                    "single_calls_p50_ms": s["p50_ms"],
                    "single_calls_fps": round(batch * 1000 / s["p50_ms"], 1),
                }
            )
            print(json.dumps(rows[-1]))
        channel.close()
    finally:
        server.stop(grace=None)
    return rows


def bench_pipeline(seconds: float, batch_sizes: list[int]) -> list[dict[str, Any]]:
    """8 virtual cameras through the batched pipeline at different batch sizes."""
    from inference_service.detector_accelerated import load_best_detector
    from inference_service.server_accelerated import create_server
    from stream_ingestion.ingest_batched import (
        BatchedConfig,
        BatchedPipeline,
        virtual_camera_sources,
    )

    detector = load_best_detector()
    rows = []
    for batch in batch_sizes:
        server, port = create_server(detector, address="localhost:0")
        server.start()
        try:
            summary = BatchedPipeline(
                BatchedConfig(
                    sources=virtual_camera_sources(str(VIDEO), 8),
                    target=f"localhost:{port}",
                    batch_size=batch,
                    max_wait_ms=50,
                    target_fps=10,  # 8 cameras x 10 FPS = 80 FPS offered: more than capacity
                    max_seconds=seconds,
                )
            ).run()
        finally:
            server.stop(grace=None)
        row = {
            "model": detector.candidate.path.name,
            "cameras": 8,
            "batch_size": batch,
            "throughput_fps": summary.get("throughput_fps"),
            "avg_batch_size": summary.get("avg_batch_size"),
            "frame_latency_p50_ms": summary.get("frame_latency_p50_ms"),
            "frame_latency_p95_ms": summary.get("frame_latency_p95_ms"),
            "dropped_frames": summary.get("buffer_dropped", 0),
        }
        rows.append(row)
        print(json.dumps(row))
    return rows


def plot(model_rows: list[dict[str, Any]]) -> None:
    """Draw FPS and per-frame latency against batch size for every model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for model in sorted({r["model"] for r in model_rows}):
        rows = [r for r in model_rows if r["model"] == model]
        label = f"{rows[0]['runtime']} {rows[0]['precision']}"
        ax1.plot([r["batch"] for r in rows], [r["fps"] for r in rows], marker="o", label=label)
        ax2.plot([r["batch"] for r in rows], [r["p50_ms"] for r in rows], marker="o", label=label)
    for ax, title, ylabel in (
        (ax1, "Throughput vs batch size", "frames / second"),
        (ax2, "Batch latency (p50) vs batch size", "ms per batch"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.set_xlabel("batch size")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.suptitle(f"YOLO26n 960 px on {platform.processor() or platform.machine()} CPU")
    fig.tight_layout()
    fig.savefig(REPORTS / "fps_vs_batch.png", dpi=120)


def write_markdown(results: dict[str, Any]) -> None:
    """Render ``reports/benchmark.md`` from the collected results."""
    lines = ["# Benchmark report", "", f"Machine: {results['machine']}", ""]
    if results.get("model"):
        lines += [
            "## Model runtimes (model call only)",
            "",
            "| Runtime | Precision | Batch | Latency p50 (ms) | p95 (ms) | ms / frame | FPS |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['runtime']} | {r['precision']} | {r['batch']} | {r['p50_ms']} | "
            f"{r['p95_ms']} | {r['per_frame_ms']} | {r['fps']} |"
            for r in results["model"]
        ]
    if results.get("grpc"):
        lines += [
            "",
            "## gRPC end-to-end: one DetectBatch vs N concurrent Detect calls",
            "",
            "| Model | Batch | DetectBatch p50 (ms) | p95 (ms) | FPS | N x Detect p50 (ms) | FPS |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['model']} | {r['batch']} | {r['batch_p50_ms']} | {r['batch_p95_ms']} | "
            f"{r['batch_fps']} | {r['single_calls_p50_ms']} | {r['single_calls_fps']} |"
            for r in results["grpc"]
        ]
    if results.get("pipeline"):
        lines += [
            "",
            "## 8-camera pipeline",
            "",
            "| Model | Client batch size | Avg batch | Throughput (FPS) | "
            "Frame latency p50 (ms) | p95 (ms) | Dropped |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['model']} | {r['batch_size']} | {r['avg_batch_size']} | "
            f"{r['throughput_fps']} | {r['frame_latency_p50_ms']} | "
            f"{r['frame_latency_p95_ms']} | {r['dropped_frames']} |"
            for r in results["pipeline"]
        ]
    (REPORTS / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the selected experiments and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["model", "grpc", "pipeline"], action="append")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--pipeline-seconds", type=float, default=20)
    args = parser.parse_args()
    todo = args.only or ["model", "grpc", "pipeline"]

    REPORTS.mkdir(exist_ok=True)
    out_file = REPORTS / "benchmark.json"
    results: dict[str, Any] = (
        json.loads(out_file.read_text(encoding="utf-8")) if out_file.is_file() else {}
    )
    results["machine"] = f"{platform.platform()} · {platform.processor() or platform.machine()}"
    frames = load_frames()

    if "model" in todo:
        rows = []
        for candidate in all_candidates():
            rows += bench_model(candidate, frames, args.batches)
        results["model"] = rows
        plot(rows)
    if "grpc" in todo:
        results["grpc"] = bench_grpc(frames, args.batches)
    if "pipeline" in todo:
        results["pipeline"] = bench_pipeline(args.pipeline_seconds, [1, 8])
    results["selected_model"] = discover_candidates()[0].path.name
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(results)
    print((REPORTS / "benchmark.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
