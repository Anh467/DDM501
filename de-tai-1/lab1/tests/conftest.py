"""Shared fixtures: a fake detector, sample images and pytest-grpc wiring.

pytest-grpc starts an in-process gRPC server built from the three fixtures
``grpc_add_to_server``, ``grpc_servicer`` and ``grpc_stub_cls`` and gives the
tests a ready ``grpc_stub``. Run with ``--grpc-fake-server`` to replace the
network channel by an in-memory mock channel.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from inference_service.detector import Box, DetectionResult, decode_image
from inference_service.server import ObjectDetectorServicer
from protos import detector_pb2_grpc

ROOT = Path(__file__).resolve().parent.parent
BEST_WEIGHTS = ROOT / "models" / "best.pt"
VAL_IMAGES = ROOT / "data" / "val" / "images"
SAMPLE_IMAGE = ROOT / "tests" / "assets" / "sample_signs.jpg"


class FakeDetector:
    """Detector double: validates input like the real one, returns one fixed box."""

    model_version = "fake-1"
    class_names = ["prohibitory", "danger", "mandatory", "other"]
    imgsz = 640
    conf = 0.25
    device = "cpu"

    def __init__(self) -> None:
        """Start with no recorded calls."""
        self.calls: list[float | None] = []
        self.fail_with: Exception | None = None

    def predict(self, image_bytes: bytes, conf: float | None = None) -> DetectionResult:
        """Validate the bytes, then return one "mandatory" sign in the top-left corner."""
        image = decode_image(image_bytes)
        self.calls.append(conf)
        if self.fail_with is not None:
            raise self.fail_with
        height, width = image.shape[:2]
        box = Box(2, "mandatory", 0.9, 10.0, 10.0, 60.0, 60.0)
        return DetectionResult(boxes=[box], width=width, height=height, inference_ms=1.5)


def jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    """Encode a synthetic test image (gradient + blue disc) as JPEG."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = np.linspace(0, 255, width, dtype=np.uint8)[None, :, None]
    cv2.circle(image, (width // 2, height // 2), min(width, height) // 4, (200, 80, 20), -1)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return buffer.tobytes()


@pytest.fixture(scope="module")
def fake_detector() -> FakeDetector:
    """One fake detector per test module (shared with the gRPC server)."""
    return FakeDetector()


@pytest.fixture(scope="module")
def grpc_add_to_server():
    """pytest-grpc: function that registers the servicer."""
    return detector_pb2_grpc.add_ObjectDetectorServicer_to_server


@pytest.fixture(scope="module")
def grpc_servicer(fake_detector: FakeDetector) -> ObjectDetectorServicer:
    """pytest-grpc: servicer under test, backed by the fake detector."""
    return ObjectDetectorServicer(fake_detector)


@pytest.fixture(scope="module")
def grpc_stub_cls(grpc_channel):
    """pytest-grpc: client stub class."""
    return detector_pb2_grpc.ObjectDetectorStub


@pytest.fixture
def sample_jpeg() -> bytes:
    """A valid 320x240 JPEG."""
    return jpeg_bytes()
