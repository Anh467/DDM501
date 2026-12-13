"""Shared fixtures: a fake batched detector, JPEG helpers and pytest-grpc wiring."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from inference_service.detector import Box, DetectionResult, InvalidImageError, decode_image
from inference_service.detector_accelerated import (
    BatchResult,
    BatchTooLargeError,
    EmptyBatchError,
    FrameOutcome,
)
from inference_service.server_accelerated import BatchedObjectDetectorServicer
from protos import detector_pb2_grpc

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
SAMPLE_IMAGE = ROOT / "tests" / "assets" / "sample_signs.jpg"


def jpeg_bytes(width: int = 320, height: int = 240, value: int = 100) -> bytes:
    """Encode a synthetic frame as JPEG."""
    image = np.full((height, width, 3), value, np.uint8)
    cv2.circle(image, (width // 2, height // 2), min(width, height) // 4, (30, 30, 220), -1)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


class FakeBatchDetector:
    """Batched detector double: validates frames like the real one, one box per frame."""

    model_version = "fake-batch-1"
    class_names = ["prohibitory", "danger", "mandatory", "other"]
    imgsz = 960
    conf = 0.25
    device = "cpu"
    runtime = "fake"
    precision = "fp16"
    max_batch_size = 16

    def __init__(self) -> None:
        """Record calls for assertions."""
        self.batch_sizes: list[int] = []
        self.thresholds: list[float | None] = []
        self.fail_with: Exception | None = None

    def predict_batch(self, images: list[bytes], conf: float | None = None) -> BatchResult:
        """Validate each frame, then return one 'prohibitory' box per valid frame."""
        if not images:
            raise EmptyBatchError("batch contains no frames")
        if len(images) > self.max_batch_size:
            raise BatchTooLargeError(f"batch has {len(images)} frames")
        if self.fail_with is not None:
            raise self.fail_with
        outcomes = []
        for payload in images:
            try:
                frame = decode_image(payload)
            except InvalidImageError as exc:
                outcomes.append(FrameOutcome(error=str(exc)))
                continue
            h, w = frame.shape[:2]
            box = Box(0, "prohibitory", 0.9, 5.0, 5.0, 50.0, 50.0)
            outcomes.append(FrameOutcome(boxes=[box], width=w, height=h))
        valid = sum(o.ok for o in outcomes)
        self.batch_sizes.append(valid)
        self.thresholds.append(conf)
        return BatchResult(outcomes, valid, preprocess_ms=1.0, inference_ms=10.0 * valid)

    def predict(self, image_bytes: bytes, conf: float | None = None) -> DetectionResult:
        """Single-frame API (Lab 1 Detect)."""
        decode_image(image_bytes)
        outcome = self.predict_batch([image_bytes], conf).outcomes[0]
        return DetectionResult(outcome.boxes, outcome.width, outcome.height, 10.0)


@pytest.fixture(scope="module")
def fake_detector() -> FakeBatchDetector:
    """One fake detector per module, shared with the in-process server."""
    return FakeBatchDetector()


@pytest.fixture(scope="module")
def grpc_add_to_server():
    """pytest-grpc: servicer registration function."""
    return detector_pb2_grpc.add_ObjectDetectorServicer_to_server


@pytest.fixture(scope="module")
def grpc_servicer(fake_detector: FakeBatchDetector) -> BatchedObjectDetectorServicer:
    """pytest-grpc: the batched servicer under test."""
    return BatchedObjectDetectorServicer(fake_detector)


@pytest.fixture(scope="module")
def grpc_stub_cls(grpc_channel):
    """pytest-grpc: client stub class."""
    return detector_pb2_grpc.ObjectDetectorStub
