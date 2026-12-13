"""Integration tests of the gRPC pipeline: happy paths and edge cases.

* Server tests use pytest-grpc (in-process server, real HTTP/2 channel, or an
  in-memory mock channel with ``--grpc-fake-server``) and a fake detector.
* ``test_real_model_*`` load ``models/best.pt`` and are skipped if it is missing.
* Ingestion tests cover resizing, JPEG compression, reconnection and the
  behaviour when the inference server is down.
"""

from __future__ import annotations

import threading
import time

import cv2
import grpc
import numpy as np
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from inference_service.detector import (
    MAX_IMAGE_BYTES,
    CorruptedImageError,
    EmptyImageError,
    ImageTooLargeError,
    InvalidImageSizeError,
    decode_image,
)
from inference_service.server import MAX_MESSAGE_BYTES, SERVICE_NAME, create_server
from protos import detector_pb2, detector_pb2_grpc
from stream_ingestion.ingest import (
    Frame,
    FrameReceiver,
    IngestionPipeline,
    LatestQueue,
    PipelineConfig,
    PredictionWorker,
    Stats,
    encode_jpeg,
    parse_sources,
    resize_frame,
)
from stream_ingestion.render import draw_detections
from tests.conftest import BEST_WEIGHTS, SAMPLE_IMAGE, VAL_IMAGES, FakeDetector, jpeg_bytes


def request(image: bytes, **kwargs) -> detector_pb2.FrameRequest:
    """Build a FrameRequest with sensible defaults."""
    return detector_pb2.FrameRequest(
        image=image, camera_id=kwargs.pop("camera_id", "cam1"), frame_id=7, **kwargs
    )


# ================================================================ gRPC server
def test_detect_happy_path(grpc_stub, sample_jpeg: bytes) -> None:
    """A valid JPEG returns detections and echoes the request ids."""
    response = grpc_stub.Detect(request(sample_jpeg, timestamp_ms=123))
    assert response.camera_id == "cam1" and response.frame_id == 7
    assert response.timestamp_ms == 123
    assert (response.image_width, response.image_height) == (320, 240)
    assert len(response.detections) == 1
    det = response.detections[0]
    assert det.class_name == "mandatory" and det.class_id == 2
    assert det.box.x2 > det.box.x1 and det.box.y2 > det.box.y1
    assert response.model_version == "fake-1"


def test_png_is_accepted(grpc_stub) -> None:
    """PNG payloads are decoded as well."""
    ok, png = cv2.imencode(".png", np.full((64, 64, 3), 128, np.uint8))
    assert ok
    assert grpc_stub.Detect(request(png.tobytes())).image_width == 64


def test_detect_empty_payload(grpc_stub) -> None:
    """An empty payload is rejected with INVALID_ARGUMENT."""
    with pytest.raises(grpc.RpcError) as err:
        grpc_stub.Detect(request(b""))
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "empty" in err.value.details()


def test_detect_corrupted_bytes(grpc_stub, sample_jpeg: bytes) -> None:
    """Random or truncated bytes are rejected with INVALID_ARGUMENT."""
    for payload in (b"\x00\x01garbage" * 50, sample_jpeg[:40]):
        with pytest.raises(grpc.RpcError) as err:
            grpc_stub.Detect(request(payload))
        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "corrupted" in err.value.details()


def test_detect_image_too_small(grpc_stub) -> None:
    """A valid but tiny image (below 32 px) is rejected."""
    with pytest.raises(grpc.RpcError) as err:
        grpc_stub.Detect(request(jpeg_bytes(16, 16)))
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "outside the allowed range" in err.value.details()


def test_detect_invalid_threshold(grpc_stub, sample_jpeg: bytes) -> None:
    """Confidence thresholds outside [0, 1) are rejected."""
    with pytest.raises(grpc.RpcError) as err:
        grpc_stub.Detect(request(sample_jpeg, conf_threshold=1.5))
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_threshold_is_forwarded(grpc_stub, fake_detector: FakeDetector, sample_jpeg: bytes) -> None:
    """A custom threshold reaches the detector; 0 means 'server default'."""
    fake_detector.calls.clear()
    grpc_stub.Detect(request(sample_jpeg, conf_threshold=0.6))
    grpc_stub.Detect(request(sample_jpeg))
    assert fake_detector.calls[0] == pytest.approx(0.6)
    assert fake_detector.calls[1] is None


def test_model_failure_returns_internal(
    grpc_stub, fake_detector: FakeDetector, sample_jpeg: bytes
) -> None:
    """Unexpected model errors become INTERNAL without leaking details."""
    fake_detector.fail_with = RuntimeError("CUDA out of memory")
    try:
        with pytest.raises(grpc.RpcError) as err:
            grpc_stub.Detect(request(sample_jpeg))
    finally:
        fake_detector.fail_with = None
    assert err.value.code() == grpc.StatusCode.INTERNAL
    assert "CUDA" not in err.value.details()


def test_detect_stream_returns_one_response_per_frame(grpc_stub) -> None:
    """The bidirectional stream answers every frame in order."""
    frames = [request(jpeg_bytes(), camera_id="cam2") for _ in range(5)]
    for i, frame in enumerate(frames):
        frame.frame_id = i
    responses = list(grpc_stub.DetectStream(iter(frames)))
    assert [r.frame_id for r in responses] == list(range(5))
    assert all(r.camera_id == "cam2" for r in responses)


def test_detect_stream_aborts_on_bad_frame(grpc_stub) -> None:
    """A corrupted frame ends the stream with INVALID_ARGUMENT after valid ones."""
    frames = iter([request(jpeg_bytes()), request(b"broken bytes")])
    received = []
    with pytest.raises(grpc.RpcError) as err:
        for response in grpc_stub.DetectStream(frames):
            received.append(response)
    assert len(received) == 1
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_model_info(grpc_stub) -> None:
    """GetModelInfo exposes the class list of the model."""
    info = grpc_stub.GetModelInfo(detector_pb2.ModelInfoRequest())
    assert list(info.class_names) == ["prohibitory", "danger", "mandatory", "other"]
    assert info.input_size == 640


# ===================================================== real network server
@pytest.fixture(scope="module")
def tcp_server():
    """The production server factory on a random local port (real HTTP/2)."""
    server, port = create_server(FakeDetector(), address="localhost:0")
    server.start()
    yield f"localhost:{port}"
    server.stop(grace=None)


def test_health_check_serving(tcp_server: str) -> None:
    """The grpc.health.v1 service reports SERVING for the detector."""
    with grpc.insecure_channel(tcp_server) as channel:
        stub = health_pb2_grpc.HealthStub(channel)
        reply = stub.Check(health_pb2.HealthCheckRequest(service=SERVICE_NAME), timeout=5)
    assert reply.status == health_pb2.HealthCheckResponse.SERVING


def test_oversized_message_resource_exhausted(tcp_server: str) -> None:
    """Messages above the server limit are refused by gRPC itself."""
    with grpc.insecure_channel(
        tcp_server, options=[("grpc.max_send_message_length", MAX_MESSAGE_BYTES * 2)]
    ) as channel:
        stub = detector_pb2_grpc.ObjectDetectorStub(channel)
        with pytest.raises(grpc.RpcError) as err:
            stub.Detect(request(b"\xff" * (MAX_MESSAGE_BYTES + 1024)), timeout=10)
    assert err.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED


def test_server_unavailable() -> None:
    """Calling a port with no server fails fast with UNAVAILABLE."""
    with grpc.insecure_channel("localhost:1") as channel:
        stub = detector_pb2_grpc.ObjectDetectorStub(channel)
        with pytest.raises(grpc.RpcError) as err:
            stub.Detect(request(jpeg_bytes()), timeout=2)
    assert err.value.code() == grpc.StatusCode.UNAVAILABLE


# ================================================================ validation
@pytest.mark.parametrize(
    ("payload", "error"),
    [
        (b"", EmptyImageError),
        (b"\x00" * (MAX_IMAGE_BYTES + 1), ImageTooLargeError),
        (b"not an image", CorruptedImageError),
        (jpeg_bytes(8, 8), InvalidImageSizeError),
    ],
)
def test_decode_image_rejects_bad_input(payload: bytes, error: type[Exception]) -> None:
    """Each kind of bad input raises its own error type."""
    with pytest.raises(error):
        decode_image(payload)


# ================================================================== real model
@pytest.fixture(scope="module")
def real_detector():
    """The fine-tuned YOLO26 model, if it has been trained."""
    if not BEST_WEIGHTS.is_file():
        pytest.skip("models/best.pt not found: run train_yolo26.py first")
    from inference_service.detector import YoloDetector

    return YoloDetector(BEST_WEIGHTS, warmup=False)


def test_real_model_loads_with_custom_classes(real_detector) -> None:
    """best.pt loads through the Ultralytics API with the 4 sign classes."""
    assert real_detector.class_names == ["prohibitory", "danger", "mandatory", "other"]


def test_real_model_detects_signs(real_detector) -> None:
    """The fine-tuned model finds traffic signs in a validation frame."""
    image_path = SAMPLE_IMAGE if SAMPLE_IMAGE.is_file() else next(VAL_IMAGES.glob("*.jpg"), None)
    if image_path is None:
        pytest.skip("no sample image available")
    result = real_detector.predict(image_path.read_bytes())
    assert result.boxes, "expected at least one traffic sign"
    for box in result.boxes:
        assert box.class_name in real_detector.class_names
        assert 0 <= box.x1 < box.x2 <= result.width and 0 <= box.y1 < box.y2 <= result.height


def test_real_model_empty_frame_has_no_signs(real_detector) -> None:
    """A blank frame produces no detections (no hallucinated boxes)."""
    ok, buffer = cv2.imencode(".jpg", np.full((480, 640, 3), 127, np.uint8))
    assert ok and real_detector.predict(buffer.tobytes()).boxes == []


# ================================================================== ingestion
def test_resize_keeps_aspect_ratio() -> None:
    """Frames are downscaled to the target width; small frames are untouched."""
    big = np.zeros((1080, 1920, 3), np.uint8)
    assert resize_frame(big, 960).shape == (540, 960, 3)
    small = np.zeros((240, 320, 3), np.uint8)
    assert resize_frame(small, 960) is small


def test_jpeg_compression_reduces_size() -> None:
    """JPEG encoding shrinks a raw frame and lower quality shrinks it more."""
    rng = np.random.default_rng(0)
    frame = cv2.GaussianBlur(rng.integers(0, 255, (540, 960, 3), dtype=np.uint8), (9, 9), 0)
    high, low = encode_jpeg(frame, 95), encode_jpeg(frame, 50)
    assert len(low) < len(high) < frame.nbytes / 5
    assert decode_image(low).shape == frame.shape


def test_latest_queue_drops_oldest() -> None:
    """When full, the queue keeps the newest frames and counts the drops."""
    stats = Stats()
    q: LatestQueue[int] = LatestQueue(2, stats, "q")
    for i in range(5):
        q.put(i)
    assert [q.get(), q.get(), q.get(timeout=0.01)] == [3, 4, None]
    assert stats.snapshot()["q_dropped"] == 3


class FlakyCapture:
    """Fake cv2.VideoCapture: closed on the first opens, then yields N frames."""

    opens = 0

    def __init__(self, fail_first: int, frames: int) -> None:
        """Configure failures and frame count."""
        FlakyCapture.opens += 1
        self.ok = FlakyCapture.opens > fail_first
        self.remaining = frames

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV API
        """Whether the open succeeded."""
        return self.ok

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return a 1280x720 frame until exhausted."""
        if self.remaining <= 0:
            return False, None
        self.remaining -= 1
        return True, np.full((720, 1280, 3), 90, np.uint8)

    def release(self) -> None:
        """Nothing to release."""


def make_receiver(factory, **kwargs) -> tuple[FrameReceiver, LatestQueue[Frame], Stats]:
    """Build a receiver for a live (RTSP) source with fast backoff."""
    stats = Stats()
    out: LatestQueue[Frame] = LatestQueue(100, stats, "queue1")
    receiver = FrameReceiver(
        "cam1",
        "rtsp://camera.invalid/stream",
        out,
        threading.Event(),
        stats,
        max_width=640,
        target_fps=0,
        backoff_initial=0.01,
        backoff_max=0.02,
        capture_factory=factory,
        **kwargs,
    )
    return receiver, out, stats


def test_receiver_reconnects_after_failures() -> None:
    """The receiver retries with backoff, then streams resized JPEG frames."""
    FlakyCapture.opens = 0
    receiver, out, stats = make_receiver(lambda _src: FlakyCapture(2, 3), max_reconnects=4)
    receiver.start()
    frames = [out.get(timeout=2) for _ in range(3)]
    receiver.stop_event.set()
    receiver.join(timeout=2)
    assert all(f is not None for f in frames)
    assert frames[0].image.shape == (360, 640, 3)
    assert frames[0].jpeg[:2] == b"\xff\xd8"  # JPEG magic number
    assert [f.frame_id for f in frames] == [1, 2, 3]
    assert stats.snapshot()["cam1_reconnects"] >= 2


def test_receiver_gives_up_after_max_reconnects() -> None:
    """A camera that never comes back stops after max_reconnects attempts."""
    FlakyCapture.opens = 0
    receiver, _, _ = make_receiver(lambda _src: FlakyCapture(99, 0), max_reconnects=3)
    receiver.start()
    receiver.join(timeout=3)
    assert not receiver.is_alive()
    assert "gave up after 3" in receiver.finished_reason


def test_prediction_worker_survives_server_down() -> None:
    """With no server the worker counts the error and keeps running."""
    stats = Stats()
    worker = PredictionWorker(
        LatestQueue(4),
        LatestQueue(4),
        threading.Event(),
        stats,
        target="localhost:1",
        timeout_s=0.5,
    )
    image = np.zeros((240, 320, 3), np.uint8)
    frame = Frame("cam1", 1, int(time.time() * 1000), image, encode_jpeg(image))
    assert worker.predict(frame) is None
    worker.close()
    counters = stats.snapshot()
    assert (
        counters.get("rpc_error_deadline_exceeded", 0) + counters.get("rpc_error_unavailable", 0)
        == 1
    )


def test_end_to_end_pipeline(tcp_server: str, tmp_path) -> None:
    """Video file -> receiver -> gRPC -> renderer -> annotated video."""
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), 10, (640, 360))
    for i in range(6):
        frame = np.full((360, 640, 3), 30 * i, np.uint8)
        writer.write(frame)
    writer.release()

    config = PipelineConfig(
        sources={"cam1": str(video)},
        target=tcp_server,
        target_fps=0,
        output_dir=str(tmp_path / "out"),
    )
    counters = IngestionPipeline(config).run()
    assert counters["cam1_frames"] == 6
    assert counters["predictions"] == 6
    assert counters["rendered"] == 6
    assert (tmp_path / "out" / "cam1.mp4").stat().st_size > 0


def test_draw_detections_marks_box() -> None:
    """The renderer paints the box onto a copy of the frame."""
    image = np.zeros((200, 200, 3), np.uint8)
    response = detector_pb2.DetectionResponse(
        camera_id="cam1",
        detections=[
            detector_pb2.Detection(
                class_name="danger",
                confidence=0.9,
                box=detector_pb2.BoundingBox(x1=50, y1=50, x2=150, y2=150),
            )
        ],
    )
    out = draw_detections(image, response)
    assert out[150, 100].any() and not image.any()


def test_parse_sources() -> None:
    """Named and unnamed sources are both accepted."""
    assert parse_sources(["front=rtsp://h:8554/a", "videos/b.mp4"]) == {
        "front": "rtsp://h:8554/a",
        "cam2": "videos/b.mp4",
    }


# ========================================== client over a mock gRPC channel
@pytest.fixture
def mock_channel():
    """Official grpc_testing mock channel: the test plays the server."""
    import grpc_testing

    service = detector_pb2.DESCRIPTOR.services_by_name["ObjectDetector"]
    channel = grpc_testing.channel([service], grpc_testing.strict_real_time())
    return channel, service.methods_by_name["Detect"]


def _worker_on(channel) -> tuple[PredictionWorker, Stats]:
    stats = Stats()
    worker = PredictionWorker(
        LatestQueue(4),
        LatestQueue(4),
        threading.Event(),
        stats,
        channel=channel,
        wait_for_ready=False,  # not supported by grpc_testing channels
    )
    return worker, stats


def _frame() -> Frame:
    image = np.zeros((240, 320, 3), np.uint8)
    return Frame("cam9", 42, 1000, image, encode_jpeg(image))


def test_client_sends_frame_over_mock_channel(mock_channel) -> None:
    """The ingestion client sends the JPEG and ids and parses the answer."""
    channel, detect = mock_channel
    worker, stats = _worker_on(channel)
    result: dict[str, object] = {}
    thread = threading.Thread(target=lambda: result.update(p=worker.predict(_frame())))
    thread.start()

    _metadata, sent, rpc = channel.take_unary_unary(detect)
    assert sent.camera_id == "cam9" and sent.frame_id == 42
    assert sent.image[:2] == b"\xff\xd8"
    reply = detector_pb2.DetectionResponse(
        camera_id="cam9", frame_id=42, detections=[detector_pb2.Detection(class_name="danger")]
    )
    rpc.terminate(reply, (), grpc.StatusCode.OK, "")
    thread.join(timeout=5)

    prediction = result["p"]
    assert prediction is not None
    assert prediction.response.detections[0].class_name == "danger"
    assert stats.snapshot()["predictions"] == 1


def test_client_handles_error_status_over_mock_channel(mock_channel) -> None:
    """An INVALID_ARGUMENT answer is counted and the frame is dropped."""
    channel, detect = mock_channel
    worker, stats = _worker_on(channel)
    result: dict[str, object] = {}
    thread = threading.Thread(target=lambda: result.update(p=worker.predict(_frame())))
    thread.start()
    _metadata, _sent, rpc = channel.take_unary_unary(detect)
    rpc.terminate(None, (), grpc.StatusCode.INVALID_ARGUMENT, "image bytes are corrupted")
    thread.join(timeout=5)
    assert result["p"] is None
    assert stats.snapshot()["rpc_error_invalid_argument"] == 1
