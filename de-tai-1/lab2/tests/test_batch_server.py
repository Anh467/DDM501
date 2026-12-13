"""Functional tests: batched gRPC server, engine selection, client-side batching."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import grpc
import numpy as np
import pytest

from inference_service import detector_accelerated as da
from inference_service.server_accelerated import create_server
from protos import detector_pb2, detector_pb2_grpc
from stream_ingestion.ingest import Frame, Stats, encode_jpeg, is_live_source
from stream_ingestion.ingest_batched import (
    BatchBuffer,
    BatchDispatcher,
    BatchedConfig,
    BatchedPipeline,
    BatchStats,
    open_source,
    virtual_camera_sources,
)
from tests.conftest import ROOT, FakeBatchDetector, jpeg_bytes

DEMO = ROOT / "data" / "demo" / "demo.mp4"


def batch(*images: bytes, **kwargs) -> detector_pb2.BatchRequest:
    """Build a BatchRequest, one camera per frame."""
    return detector_pb2.BatchRequest(
        frames=[
            detector_pb2.FrameRequest(image=img, camera_id=f"cam{i + 1}", frame_id=i)
            for i, img in enumerate(images)
        ],
        **kwargs,
    )


# ============================================================ batched server
def test_batch_happy_path(grpc_stub, fake_detector: FakeBatchDetector) -> None:
    """Every frame of the batch is answered, in order, from one model call."""
    fake_detector.batch_sizes.clear()
    response = grpc_stub.DetectBatch(batch(*(jpeg_bytes() for _ in range(8)), batch_id="b1"))
    assert response.batch_id == "b1"
    assert response.batch_size == 8 and fake_detector.batch_sizes == [8]
    assert [r.camera_id for r in response.results] == [f"cam{i}" for i in range(1, 9)]
    assert [r.frame_id for r in response.results] == list(range(8))
    assert all(r.status == detector_pb2.FRAME_OK for r in response.results)
    assert response.results[0].detections[0].class_name == "prohibitory"
    assert response.results[0].image_width == 320


def test_batch_isolates_bad_frames(grpc_stub) -> None:
    """Empty and corrupted frames fail alone; the rest of the batch is served."""
    response = grpc_stub.DetectBatch(batch(jpeg_bytes(), b"", b"corrupted bytes", jpeg_bytes()))
    statuses = [r.status for r in response.results]
    assert statuses == [
        detector_pb2.FRAME_OK,
        detector_pb2.FRAME_INVALID,
        detector_pb2.FRAME_INVALID,
        detector_pb2.FRAME_OK,
    ]
    assert "empty" in response.results[1].error
    assert "corrupted" in response.results[2].error
    assert response.batch_size == 2
    assert not response.results[1].detections


def test_batch_all_frames_invalid(grpc_stub) -> None:
    """A batch with only bad frames still answers OK with per-frame errors."""
    response = grpc_stub.DetectBatch(batch(b"", jpeg_bytes(8, 8)))
    assert response.batch_size == 0
    assert all(r.status == detector_pb2.FRAME_INVALID for r in response.results)
    assert "outside the allowed range" in response.results[1].error


def test_empty_batch_rejected(grpc_stub) -> None:
    """A request without frames is INVALID_ARGUMENT."""
    with pytest.raises(grpc.RpcError) as err:
        grpc_stub.DetectBatch(detector_pb2.BatchRequest())
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "no frames" in err.value.details()


def test_oversized_batch_rejected(grpc_stub) -> None:
    """More frames than max_batch_size is INVALID_ARGUMENT."""
    with pytest.raises(grpc.RpcError) as err:
        grpc_stub.DetectBatch(batch(*(jpeg_bytes(64, 64) for _ in range(17))))
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "17 frames" in err.value.details()


def test_batch_invalid_threshold(grpc_stub) -> None:
    """A confidence threshold outside [0, 1) is rejected."""
    with pytest.raises(grpc.RpcError) as err:
        grpc_stub.DetectBatch(batch(jpeg_bytes(), conf_threshold=2.0))
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_batch_threshold_forwarded(grpc_stub, fake_detector: FakeBatchDetector) -> None:
    """The batch-level threshold reaches the detector."""
    fake_detector.thresholds.clear()
    grpc_stub.DetectBatch(batch(jpeg_bytes(), conf_threshold=0.5))
    assert fake_detector.thresholds == [pytest.approx(0.5)]


def test_batch_model_failure_is_internal(grpc_stub, fake_detector: FakeBatchDetector) -> None:
    """Unexpected model errors become INTERNAL without details."""
    fake_detector.fail_with = RuntimeError("segfault in kernel")
    try:
        with pytest.raises(grpc.RpcError) as err:
            grpc_stub.DetectBatch(batch(jpeg_bytes()))
    finally:
        fake_detector.fail_with = None
    assert err.value.code() == grpc.StatusCode.INTERNAL
    assert "segfault" not in err.value.details()


def test_single_detect_still_works(grpc_stub) -> None:
    """The Lab 1 Detect RPC is unchanged (backward compatibility)."""
    response = grpc_stub.Detect(detector_pb2.FrameRequest(image=jpeg_bytes(), camera_id="old"))
    assert response.camera_id == "old" and len(response.detections) == 1


def test_model_info_reports_runtime(grpc_stub) -> None:
    """GetModelInfo exposes runtime, precision and the batch limit."""
    info = grpc_stub.GetModelInfo(detector_pb2.ModelInfoRequest())
    assert (info.runtime, info.precision, info.max_batch_size) == ("fake", "fp16", 16)


def test_large_batch_over_network() -> None:
    """16 full-size JPEG frames fit in one message through a real HTTP/2 server."""
    server, port = create_server(FakeBatchDetector(), address="localhost:0")
    server.start()
    try:
        frame = jpeg_bytes(1360, 800)
        with grpc.insecure_channel(f"localhost:{port}") as channel:
            stub = detector_pb2_grpc.ObjectDetectorStub(channel)
            response = stub.DetectBatch(batch(*([frame] * 16)), timeout=10)
        assert response.batch_size == 16
    finally:
        server.stop(grace=None)


# =========================================================== engine selection
def _touch(directory: Path, *names: str) -> None:
    for name in names:
        path = directory / name
        if name.endswith("_openvino_model"):
            path.mkdir()
        else:
            path.write_bytes(b"x")


def test_selection_prefers_fastest_available(tmp_path: Path, monkeypatch) -> None:
    """OpenVINO FP16 beats ONNX and PyTorch when TensorRT is absent."""
    _touch(tmp_path, "best.pt", "best_fp32.onnx", "best_fp16_openvino_model")
    monkeypatch.setattr(da, "runtime_available", lambda rt: rt != "tensorrt")
    names = [c.path.name for c in da.discover_candidates(tmp_path, allow_int8=False)]
    assert names == ["best_fp16_openvino_model", "best_fp32.onnx", "best.pt"]


def test_selection_uses_tensorrt_on_gpu(tmp_path: Path, monkeypatch) -> None:
    """With a CUDA GPU and TensorRT installed, the .engine wins."""
    _touch(tmp_path, "best.pt", "best_fp16.engine", "best_fp16_openvino_model")
    monkeypatch.setattr(da, "runtime_available", lambda rt: True)
    assert da.discover_candidates(tmp_path)[0].runtime == "tensorrt"


def test_selection_falls_back_when_runtime_missing(tmp_path: Path, monkeypatch) -> None:
    """Models whose runtime is not installed are skipped."""
    _touch(tmp_path, "best.pt", "best_fp16_openvino_model", "best_fp32.onnx")
    monkeypatch.setattr(da, "runtime_available", lambda rt: rt in {"pytorch", "onnxruntime"})
    assert da.discover_candidates(tmp_path)[0].path.name == "best_fp32.onnx"


def test_int8_only_when_allowed(tmp_path: Path, monkeypatch) -> None:
    """INT8 models are opt-in (ALLOW_INT8=1)."""
    _touch(tmp_path, "best.pt", "best_int8.onnx", "best_fp32.onnx")
    monkeypatch.setattr(da, "runtime_available", lambda rt: rt != "tensorrt")
    assert da.discover_candidates(tmp_path, allow_int8=False)[0].precision == "fp32"
    assert da.discover_candidates(tmp_path, allow_int8=True)[0].precision == "int8"


def test_forced_model_path(monkeypatch) -> None:
    """MODEL_PATH overrides the automatic choice."""
    monkeypatch.setenv("MODEL_PATH", "models/best_fp32.onnx")
    chosen = da.select_model(Path("unused"))
    assert (chosen.runtime, chosen.precision) == ("onnxruntime", "fp32")


def test_no_model_raises(tmp_path: Path, monkeypatch) -> None:
    """An empty model folder is a clear error."""
    monkeypatch.delenv("MODEL_PATH", raising=False)
    with pytest.raises(FileNotFoundError):
        da.select_model(tmp_path)


def test_pad_to_common_shape_keeps_origin() -> None:
    """Frames are padded right/bottom only, so box coordinates stay valid."""
    small = np.full((564, 960, 3), 7, np.uint8)
    big = np.full((600, 1000, 3), 9, np.uint8)
    out = da.pad_to_common_shape([small, big])
    assert {o.shape for o in out} == {(600, 1000, 3)}
    assert (out[0][:564, :960] == 7).all() and (out[0][564:, :] == 114).all()
    same = [small, small.copy()]
    assert da.pad_to_common_shape(same) is same


# ============================================================ client buffer
def frame(camera: str, frame_id: int) -> Frame:
    """A tiny frame for buffer tests."""
    image = np.zeros((48, 64, 3), np.uint8)
    return Frame(camera, frame_id, int(time.time() * 1000), image, encode_jpeg(image))


def test_buffer_dispatches_when_full() -> None:
    """collect() returns at once when max_batch frames are waiting."""
    buffer = BatchBuffer(per_camera=4)
    for i in range(8):
        buffer.put(frame(f"cam{i % 4}", i))
    started = time.monotonic()
    out = buffer.collect(max_batch=8, max_wait_ms=1000)
    assert len(out) == 8 and time.monotonic() - started < 0.1


def test_buffer_dispatches_partial_batch_after_max_wait() -> None:
    """A partial batch leaves after max_wait_ms instead of waiting forever."""
    buffer = BatchBuffer()
    buffer.put(frame("cam1", 1))
    started = time.monotonic()
    out = buffer.collect(max_batch=8, max_wait_ms=60)
    elapsed = (time.monotonic() - started) * 1000
    assert len(out) == 1 and 40 <= elapsed < 300


def test_buffer_round_robin_is_fair() -> None:
    """A camera with many frames cannot fill the whole batch."""
    buffer = BatchBuffer(per_camera=8)
    for i in range(8):
        buffer.put(frame("busy", i))
    buffer.put(frame("quiet1", 0))
    buffer.put(frame("quiet2", 0))
    cameras = [f.camera_id for f in buffer.collect(max_batch=4, max_wait_ms=10)]
    assert {"quiet1", "quiet2"} <= set(cameras)


def test_buffer_drops_oldest_per_camera() -> None:
    """Each camera keeps only its newest frames."""
    stats = Stats()
    buffer = BatchBuffer(per_camera=2, stats=stats)
    for i in range(5):
        buffer.put(frame("cam1", i))
    assert [f.frame_id for f in buffer.collect(8, 10)] == [3, 4]
    assert stats.snapshot()["buffer_dropped"] == 3


def test_buffer_collect_stops_on_event() -> None:
    """An idle collect() returns an empty list when the pipeline stops."""
    stop = threading.Event()
    threading.Timer(0.1, stop.set).start()
    assert BatchBuffer().collect(8, 50, stop) == []


def test_virtual_cameras_have_distinct_offsets() -> None:
    """8 virtual cameras read different parts of the same video."""
    sources = virtual_camera_sources(str(DEMO), 8)
    assert list(sources) == [f"cam{i}" for i in range(1, 9)]
    offsets = [int(s.rpartition("@")[2]) for s in sources.values()]
    assert len(set(offsets)) == 8
    first = []
    for source in list(sources.values())[:2]:
        capture = open_source(source)
        ok, image = capture.read()
        capture.release()
        assert ok
        first.append(image)
    assert not np.array_equal(first[0], first[1])
    assert not is_live_source(next(iter(sources.values())))


def test_dispatcher_over_mock_channel() -> None:
    """The dispatcher sends one DetectBatch and splits the answer per frame."""
    import grpc_testing

    service = detector_pb2.DESCRIPTOR.services_by_name["ObjectDetector"]
    channel = grpc_testing.channel([service], grpc_testing.strict_real_time())
    stats, bstats = Stats(), BatchStats.empty()
    from stream_ingestion.ingest import LatestQueue

    out = LatestQueue(16)
    dispatcher = BatchDispatcher(
        BatchBuffer(),
        out,
        threading.Event(),
        stats,
        bstats,
        detector_pb2_grpc.ObjectDetectorStub(channel),
        wait_for_ready=False,
    )
    frames = [frame("cam1", 1), frame("cam2", 7)]
    worker = threading.Thread(target=dispatcher.send, args=(frames,))
    worker.start()
    _, request, rpc = channel.take_unary_unary(service.methods_by_name["DetectBatch"])
    assert [f.camera_id for f in request.frames] == ["cam1", "cam2"]
    reply = detector_pb2.BatchResponse(
        results=[
            detector_pb2.FrameResult(camera_id="cam1", frame_id=1),
            detector_pb2.FrameResult(camera_id="cam2", frame_id=7, status=1, error="bad"),
        ],
        batch_size=1,
        inference_ms=12.0,
    )
    rpc.terminate(reply, (), grpc.StatusCode.OK, "")
    worker.join(timeout=5)
    assert stats.snapshot() == {"batches": 1, "predictions": 2, "invalid_frames": 1}
    assert out.get(timeout=1).response.camera_id == "cam1"
    assert bstats.sizes == [2]


def test_pipeline_eight_cameras_batches(tmp_path: Path) -> None:
    """8 virtual cameras -> buffer -> real gRPC server: frames arrive in batches."""
    detector = FakeBatchDetector()
    server, port = create_server(detector, address="localhost:0")
    server.start()
    try:
        summary = BatchedPipeline(
            BatchedConfig(
                sources=virtual_camera_sources(str(DEMO), 8),
                target=f"localhost:{port}",
                batch_size=8,
                max_wait_ms=100,
                target_fps=10,
                max_seconds=2.0,
                output_dir=str(tmp_path),
            )
        ).run()
    finally:
        server.stop(grace=None)
    assert summary["predictions"] >= 40
    assert summary["avg_batch_size"] > 4
    assert max(detector.batch_sizes) == 8
    assert len(list(tmp_path.glob("cam*.mp4"))) == 8
