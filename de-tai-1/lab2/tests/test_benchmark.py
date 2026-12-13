"""Benchmark tests with the real exported models (Task 5.2).

They check that the compiled models exist, are smaller, keep their accuracy,
return the same detections as PyTorch, and meet latency / throughput targets
on CPU. Run them alone with ``pytest -m benchmark`` (about one minute).

Bounds are deliberately loose (2-3x slower than measured on an M1 Pro) so the
tests pass on any recent laptop CPU but still catch a broken export, a model
that silently falls back to PyTorch, or batching that stops helping.
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import pytest

from inference_service import detector_accelerated as da
from tests.conftest import MODELS, ROOT, SAMPLE_IMAGE

pytestmark = pytest.mark.benchmark

OPENVINO_FP16 = MODELS / "best_fp16_openvino_model"
OPENVINO_FP32 = MODELS / "best_fp32_openvino_model"
ONNX_FP32 = MODELS / "best_fp32.onnx"
ONNX_FP16 = MODELS / "best_fp16.onnx"
PYTORCH = MODELS / "best.pt"

#: Target from the lab: real-time for 8 cameras at 5 FPS = 40 frames/s.
MIN_BATCH8_FPS = 25.0
MAX_SINGLE_FRAME_P95_MS = 100.0


def weights_mb(path) -> float:
    """Size of the weights: the file, or the IR ``.bin`` inside a folder."""
    if path.is_dir():
        return sum(p.stat().st_size for p in path.glob("*.bin")) / 1e6
    return path.stat().st_size / 1e6


def export_log() -> dict[tuple[str, str], dict]:
    """Latest export record per (format, precision)."""
    log = json.loads((MODELS / "export_log.json").read_text(encoding="utf-8"))
    return {(r["format"], r["precision"]): r for r in log}


@pytest.fixture(scope="module")
def frames() -> list[np.ndarray]:
    """Eight distinct real frames, 960 px wide like the ingestion service.

    The sample is 960x565 and the video frames 960x564: the batch has mixed
    shapes on purpose, ``pad_to_common_shape`` must keep it fast.
    """
    from benchmark import load_frames
    from stream_ingestion.ingest import resize_frame

    return [resize_frame(cv2.imread(str(SAMPLE_IMAGE)), 960), *load_frames(7)]


@pytest.fixture(scope="module")
def openvino_fp16() -> da.AcceleratedDetector:
    """The model the server selects on CPU."""
    return da.AcceleratedDetector(da.describe(OPENVINO_FP16))


def timed(detector: da.AcceleratedDetector, images: list[np.ndarray], runs: int) -> list[float]:
    """Milliseconds per model call over ``runs`` repetitions (after one warm-up)."""
    images = da.pad_to_common_shape(images)
    detector._run(images, detector.conf)  # noqa: SLF001
    out = []
    for _ in range(runs):
        started = time.perf_counter()
        detector._run(images, detector.conf)  # noqa: SLF001
        out.append((time.perf_counter() - started) * 1000)
    return out


# ------------------------------------------------------------ export results
@pytest.mark.parametrize("path", [PYTORCH, ONNX_FP32, ONNX_FP16, OPENVINO_FP32, OPENVINO_FP16])
def test_compiled_models_exist(path) -> None:
    """Every deliverable model is in models/."""
    assert path.exists(), f"run export_accelerated.py first ({path.name} missing)"


@pytest.mark.parametrize(("fp32", "fp16"), [(ONNX_FP32, ONNX_FP16), (OPENVINO_FP32, OPENVINO_FP16)])
def test_fp16_about_half_the_size(fp32, fp16) -> None:
    """FP16 weights are 45-60% of FP32 (2 bytes vs 4 bytes per weight)."""
    ratio = weights_mb(fp16) / weights_mb(fp32)
    assert 0.45 <= ratio <= 0.60, f"{fp16.name}: {ratio:.2f}x of FP32"


@pytest.mark.parametrize(
    ("fmt", "precision", "max_drop"),
    [("onnx", "fp16", 0.005), ("openvino", "fp16", 0.005), ("openvino", "int8", 0.02)],
)
def test_accuracy_kept_after_export(fmt, precision, max_drop) -> None:
    """mAP50 on the validation split drops at most ``max_drop`` vs FP32."""
    log = export_log()
    if (fmt, precision) not in log or "mAP50" not in log[(fmt, precision)]:
        pytest.skip(f"{fmt} {precision} not validated")
    baseline = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))["mAP50"]
    assert log[(fmt, precision)]["mAP50"] >= baseline - max_drop


def test_same_detections_as_pytorch(openvino_fp16) -> None:
    """The compiled model finds the same signs as the PyTorch checkpoint."""
    image = SAMPLE_IMAGE.read_bytes()
    reference = da.AcceleratedDetector(da.describe(PYTORCH)).predict(image)
    compiled = openvino_fp16.predict(image)
    assert sorted(b.class_name for b in compiled.boxes) == sorted(
        b.class_name for b in reference.boxes
    )
    for ours, theirs in zip(
        sorted(compiled.boxes, key=lambda b: b.x1),
        sorted(reference.boxes, key=lambda b: b.x1),
        strict=True,
    ):
        assert abs(ours.x1 - theirs.x1) < 3 and abs(ours.y2 - theirs.y2) < 3
        assert abs(ours.confidence - theirs.confidence) < 0.03


# ------------------------------------------------------------ latency / FPS
def test_single_frame_latency(openvino_fp16, frames) -> None:
    """Batch-1 latency: p95 under the bound."""
    samples = timed(openvino_fp16, frames[:1], runs=15)
    p50, p95 = np.percentile(samples, [50, 95])
    print(f"\nOpenVINO FP16 batch 1: p50 {p50:.1f} ms, p95 {p95:.1f} ms")
    assert p95 < MAX_SINGLE_FRAME_P95_MS


def test_batch8_throughput(openvino_fp16, frames) -> None:
    """A batch of 8 frames (8 cameras) is processed at >= MIN_BATCH8_FPS."""
    samples = timed(openvino_fp16, frames[:8], runs=6)
    fps = 8 * 1000 / float(np.median(samples))
    print(f"\nOpenVINO FP16 batch 8: {np.median(samples):.0f} ms -> {fps:.1f} FPS")
    assert fps >= MIN_BATCH8_FPS


def test_batching_does_not_reduce_throughput(openvino_fp16, frames) -> None:
    """Per-frame cost at batch 8 is not worse than at batch 1 (+15% noise margin).

    Uses the fastest run of each: the minimum is far less sensitive to other
    processes on a laptop than the median of a handful of runs.
    """
    single = min(timed(openvino_fp16, frames[:1], runs=15))
    batched = min(timed(openvino_fp16, frames[:8], runs=6)) / 8
    print(f"\nper frame: batch 1 {single:.1f} ms, batch 8 {batched:.1f} ms")
    assert batched <= single * 1.15


def test_compiled_beats_onnx_fp32(openvino_fp16, frames) -> None:
    """The selected engine is faster than plain ONNX Runtime FP32 at batch 8."""
    onnx = da.AcceleratedDetector(da.describe(ONNX_FP32))
    ours = float(np.median(timed(openvino_fp16, frames[:8], runs=4)))
    theirs = float(np.median(timed(onnx, frames[:8], runs=4)))
    print(f"\nbatch 8: OpenVINO FP16 {ours:.0f} ms vs ONNX FP32 {theirs:.0f} ms")
    assert ours < theirs


def test_default_selection_on_this_machine(monkeypatch) -> None:
    """Without TensorRT, the server picks the OpenVINO FP16 model."""
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("ALLOW_INT8", raising=False)
    if da.runtime_available("tensorrt"):
        pytest.skip("TensorRT present: the .engine is chosen instead")
    assert da.select_model(MODELS).path.name == OPENVINO_FP16.name


def test_benchmark_report_written() -> None:
    """benchmark.py produced the table and the plot for the README."""
    assert (ROOT / "reports" / "benchmark.md").is_file()
    assert (ROOT / "reports" / "fps_vs_batch.png").is_file()


def test_mixed_shapes_do_not_slow_batch(openvino_fp16, frames) -> None:
    """Mixed frame sizes (cameras with different resolutions) keep the batch fast."""
    payloads = [cv2.imencode(".jpg", f)[1].tobytes() for f in frames[:8]]
    assert len({f.shape for f in frames[:8]}) > 1
    openvino_fp16.predict_batch(payloads)
    best = min(openvino_fp16.predict_batch(payloads).inference_ms for _ in range(4))
    uniform = min(timed(openvino_fp16, frames[1:8] + frames[1:2], runs=4))
    print(f"\nbatch 8 mixed shapes {best:.0f} ms vs same shape {uniform:.0f} ms")
    assert best < uniform * 1.25
