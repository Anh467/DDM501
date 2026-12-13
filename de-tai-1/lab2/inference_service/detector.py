"""YOLO26 loading and inference wrapper used by the gRPC server.

The wrapper validates the raw bytes before touching the model, so the server
can map every bad input to ``INVALID_ARGUMENT``:

* empty payload                       -> ``EmptyImageError``
* payload larger than ``max_bytes``   -> ``ImageTooLargeError``
* bytes that are not a decodable image -> ``CorruptedImageError``
* image smaller/larger than allowed   -> ``InvalidImageSizeError``

YOLO26 is end-to-end and NMS-free: the boxes returned by Ultralytics are
already final, no extra non-maximum suppression step is needed.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

DEFAULT_WEIGHTS = os.getenv("MODEL_PATH", "models/best.pt")
DEFAULT_IMGSZ = int(os.getenv("MODEL_IMGSZ", "960"))
DEFAULT_CONF = float(os.getenv("CONF_THRESHOLD", "0.25"))
DEFAULT_DEVICE = os.getenv("MODEL_DEVICE", "cpu")

MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MiB
MIN_SIDE = 32
MAX_SIDE = 4096


class InvalidImageError(ValueError):
    """Base class for client-side input errors (maps to INVALID_ARGUMENT)."""


class EmptyImageError(InvalidImageError):
    """The request contained no image bytes."""


class ImageTooLargeError(InvalidImageError):
    """The encoded payload exceeds the byte limit."""


class CorruptedImageError(InvalidImageError):
    """The bytes could not be decoded as an image."""


class InvalidImageSizeError(InvalidImageError):
    """The decoded image is too small or too large."""


@dataclass(frozen=True)
class Box:
    """One detection in pixel coordinates of the received image."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class DetectionResult:
    """Output of one inference call."""

    boxes: list[Box] = field(default_factory=list)
    width: int = 0
    height: int = 0
    inference_ms: float = 0.0


class Detector(Protocol):
    """Interface the gRPC servicer depends on (real model or test double)."""

    model_version: str
    class_names: list[str]
    imgsz: int
    conf: float
    device: str

    def predict(self, image_bytes: bytes, conf: float | None = None) -> DetectionResult:
        """Run detection on encoded image bytes."""


def decode_image(
    image_bytes: bytes,
    max_bytes: int = MAX_IMAGE_BYTES,
    min_side: int = MIN_SIDE,
    max_side: int = MAX_SIDE,
) -> np.ndarray:
    """Validate and decode encoded image bytes into a BGR array.

    Args:
        image_bytes: JPEG/PNG bytes.
        max_bytes: Largest accepted payload.
        min_side: Smallest accepted width/height in pixels.
        max_side: Largest accepted width/height in pixels.

    Returns:
        The decoded ``HxWx3`` uint8 image.

    Raises:
        EmptyImageError: No bytes.
        ImageTooLargeError: Payload above ``max_bytes``.
        CorruptedImageError: Not a decodable image.
        InvalidImageSizeError: Dimensions outside ``[min_side, max_side]``.
    """
    if not image_bytes:
        raise EmptyImageError("image payload is empty")
    if len(image_bytes) > max_bytes:
        raise ImageTooLargeError(f"image payload is {len(image_bytes)} bytes, limit is {max_bytes}")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise CorruptedImageError("image bytes are corrupted or not a JPEG/PNG")
    height, width = image.shape[:2]
    if min(height, width) < min_side or max(height, width) > max_side:
        raise InvalidImageSizeError(
            f"image size {width}x{height} is outside the allowed range {min_side}-{max_side} px"
        )
    return image


class YoloDetector:
    """Thread-safe wrapper around a fine-tuned YOLO26 model."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = DEFAULT_CONF,
        device: str = DEFAULT_DEVICE,
        warmup: bool = True,
    ) -> None:
        """Load the weights through the Ultralytics API.

        Args:
            weights: Path to ``best.pt``.
            imgsz: Inference size (should match training).
            conf: Default confidence threshold.
            device: ``"cpu"``, ``"mps"`` or a CUDA index such as ``"0"``.
            warmup: Run one dummy inference so the first request is fast.

        Raises:
            FileNotFoundError: If ``weights`` does not exist.
        """
        from ultralytics import YOLO

        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"model weights not found: {path}")
        self.model = YOLO(str(path), task="detect")
        self.model_version = f"{path.stem}-{int(path.stat().st_mtime)}"
        names: dict[int, str] | list[str] = self.model.names
        self.class_names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self._lock = threading.Lock()
        if warmup:
            self._run(np.zeros((imgsz, imgsz, 3), dtype=np.uint8), conf)

    def _run(self, image: np.ndarray, conf: float) -> Any:
        """Call the model under a lock (Ultralytics predictors are not thread-safe)."""
        with self._lock:
            return self.model.predict(
                image, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False
            )[0]

    def predict(self, image_bytes: bytes, conf: float | None = None) -> DetectionResult:
        """Detect traffic signs in one encoded image.

        Args:
            image_bytes: JPEG/PNG bytes.
            conf: Confidence threshold; ``None`` or ``0`` uses the default.

        Returns:
            Boxes in pixel coordinates of the decoded image, plus timing.

        Raises:
            InvalidImageError: For any invalid input (see module docstring).
        """
        image = decode_image(image_bytes)
        threshold = conf if conf and 0.0 < conf < 1.0 else self.conf
        started = time.perf_counter()
        result = self._run(image, threshold)
        elapsed_ms = (time.perf_counter() - started) * 1000

        boxes: list[Box] = []
        if result.boxes is not None and len(result.boxes):
            xyxy = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), score, cls in zip(xyxy, scores, classes, strict=False):
                boxes.append(
                    Box(
                        class_id=int(cls),
                        class_name=self.class_names[int(cls)],
                        confidence=float(score),
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                    )
                )
        height, width = image.shape[:2]
        return DetectionResult(boxes=boxes, width=width, height=height, inference_ms=elapsed_ms)
