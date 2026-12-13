"""Batched inference core that loads the fastest compiled model available (Task 3.2).

Selection
---------
``discover_candidates`` lists every model in ``models/`` that this machine can
run (file present, runtime importable, hardware present). ``select_model``
then picks one of them:

* ``MODEL_SELECT=priority`` (default): first match in ``PRIORITY``. The order
  comes from our benchmark (see README): TensorRT on NVIDIA GPUs, otherwise
  OpenVINO, then ONNX Runtime, then PyTorch.
* ``MODEL_SELECT=benchmark``: time every candidate on a dummy batch at start-up
  and keep the fastest one.
* ``MODEL_PATH=...``: force a specific file or folder.

INT8 models are skipped unless ``ALLOW_INT8=1`` because quantization costs a
little accuracy (see the export report).

Batching
--------
``predict_batch`` decodes and validates every frame, sends all valid frames
through the model as one ``(N, 3, H, W)`` tensor, and returns one outcome per
input frame in the same order. Invalid frames get an error instead of
failing the whole batch.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from inference_service.detector import (
    Box,
    DetectionResult,
    InvalidImageError,
    decode_image,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = Path(os.getenv("MODELS_DIR", str(ROOT / "models")))
DEFAULT_IMGSZ = int(os.getenv("MODEL_IMGSZ", "960"))
DEFAULT_CONF = float(os.getenv("CONF_THRESHOLD", "0.25"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "16"))

#: (relative path, runtime, precision), fastest first. See README "Engine selection".
PRIORITY: tuple[tuple[str, str, str], ...] = (
    ("best_fp16.engine", "tensorrt", "fp16"),
    ("best_int8.engine", "tensorrt", "int8"),
    ("best_fp32.engine", "tensorrt", "fp32"),
    ("best_fp16_openvino_model", "openvino", "fp16"),
    ("best_fp32_openvino_model", "openvino", "fp32"),
    ("best_int8_openvino_model", "openvino", "int8"),  # slower than FP16 on ARM (reports/)
    ("best_int8.onnx", "onnxruntime", "int8"),
    ("best_fp32.onnx", "onnxruntime", "fp32"),
    ("best_fp16.onnx", "onnxruntime", "fp16"),
    ("best.pt", "pytorch", "fp32"),
)


class EmptyBatchError(ValueError):
    """The batch contains no frames."""


class BatchTooLargeError(ValueError):
    """The batch has more frames than the server accepts."""


@dataclass(frozen=True)
class ModelCandidate:
    """A model file this machine can run."""

    path: Path
    runtime: str
    precision: str


@dataclass
class FrameOutcome:
    """Result for one frame of a batch."""

    boxes: list[Box] = field(default_factory=list)
    width: int = 0
    height: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        """Whether the frame was valid and processed."""
        return not self.error


@dataclass
class BatchResult:
    """Result of one batch call."""

    outcomes: list[FrameOutcome]
    batch_size: int
    preprocess_ms: float
    inference_ms: float


def _has_module(name: str) -> bool:
    """Tell whether ``name`` can be imported without importing it."""
    return importlib.util.find_spec(name) is not None


def runtime_available(runtime: str) -> bool:
    """Check that the runtime library (and hardware) is present.

    Args:
        runtime: ``tensorrt``, ``openvino``, ``onnxruntime`` or ``pytorch``.

    Returns:
        ``True`` if models of this runtime can be loaded here.
    """
    if runtime == "tensorrt":
        if not _has_module("tensorrt"):
            return False
        import torch

        return torch.cuda.is_available()
    if runtime == "openvino":
        return _has_module("openvino")
    if runtime == "onnxruntime":
        return _has_module("onnxruntime")
    return runtime == "pytorch"


def discover_candidates(
    models_dir: Path = DEFAULT_MODELS_DIR, allow_int8: bool | None = None
) -> list[ModelCandidate]:
    """List the models in ``models_dir`` that can run here, in priority order.

    Args:
        models_dir: Folder with ``best.pt`` and the exported models.
        allow_int8: Include INT8 models (default: ``ALLOW_INT8`` env, off).

    Returns:
        Runnable candidates, fastest expected first.
    """
    if allow_int8 is None:
        allow_int8 = os.getenv("ALLOW_INT8", "0") == "1"
    found: list[ModelCandidate] = []
    for name, runtime, precision in PRIORITY:
        path = models_dir / name
        if not path.exists() or (precision == "int8" and not allow_int8):
            continue
        if runtime_available(runtime):
            found.append(ModelCandidate(path, runtime, precision))
        else:
            logger.info("skipping %s: %s runtime not available", name, runtime)
    return found


def describe(path: Path) -> ModelCandidate:
    """Infer runtime and precision of an explicitly given model path."""
    for name, runtime, precision in PRIORITY:
        if path.name == name:
            return ModelCandidate(path, runtime, precision)
    runtime = {".engine": "tensorrt", ".onnx": "onnxruntime", ".pt": "pytorch"}.get(
        path.suffix, "openvino" if path.name.endswith("_openvino_model") else "unknown"
    )
    return ModelCandidate(path, runtime, "unknown")


class AcceleratedDetector:
    """Thread-safe batched detector over any Ultralytics-supported runtime."""

    def __init__(
        self,
        candidate: ModelCandidate,
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = DEFAULT_CONF,
        max_batch_size: int = MAX_BATCH_SIZE,
        warmup: bool = True,
    ) -> None:
        """Load the model through Ultralytics ``AutoBackend``.

        Args:
            candidate: Model to load.
            imgsz: Input size (must match the export).
            conf: Default confidence threshold.
            max_batch_size: Largest accepted batch.
            warmup: Run one dummy batch so the first request is fast.
        """
        from ultralytics import YOLO

        self.candidate = candidate
        self.model = YOLO(str(candidate.path), task="detect")
        self.runtime = candidate.runtime
        self.precision = candidate.precision
        self.device = "0" if candidate.runtime == "tensorrt" else "cpu"
        self.imgsz = imgsz
        self.conf = conf
        self.max_batch_size = max_batch_size
        mtime = int(candidate.path.stat().st_mtime)
        self.model_version = f"{candidate.path.name}-{mtime}"
        self._lock = threading.Lock()
        self.class_names: list[str] = []
        if warmup:
            self._run([np.zeros((imgsz, imgsz, 3), np.uint8)], conf)
        self.class_names = self._names()

    def _names(self) -> list[str]:
        """Class names from the loaded model's metadata."""
        names: dict[int, str] | list[str] = self.model.names
        return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    def _run(self, images: list[np.ndarray], conf: float) -> list[Any]:
        """Run the model on a list of frames as one batch."""
        with self._lock:
            return self.model.predict(
                images,
                imgsz=self.imgsz,
                conf=conf,
                device=self.device,
                batch=len(images),
                verbose=False,
            )

    def predict_batch(self, images: list[bytes], conf: float | None = None) -> BatchResult:
        """Detect objects in a batch of encoded frames.

        Args:
            images: Encoded JPEG/PNG frames.
            conf: Confidence threshold; ``None``/``0`` uses the default.

        Returns:
            One ``FrameOutcome`` per input frame, in order, plus timings.

        Raises:
            EmptyBatchError: No frames.
            BatchTooLargeError: More than ``max_batch_size`` frames.
        """
        if not images:
            raise EmptyBatchError("batch contains no frames")
        if len(images) > self.max_batch_size:
            raise BatchTooLargeError(
                f"batch has {len(images)} frames, the server accepts at most {self.max_batch_size}"
            )
        threshold = conf if conf and 0.0 < conf < 1.0 else self.conf

        started = time.perf_counter()
        outcomes: list[FrameOutcome] = []
        valid: list[tuple[int, np.ndarray]] = []
        for index, payload in enumerate(images):
            try:
                frame = decode_image(payload)
            except InvalidImageError as exc:
                outcomes.append(FrameOutcome(error=str(exc)))
                continue
            outcomes.append(FrameOutcome(width=frame.shape[1], height=frame.shape[0]))
            valid.append((index, frame))
        preprocess_ms = (time.perf_counter() - started) * 1000

        inference_ms = 0.0
        if valid:
            started = time.perf_counter()
            results = self._run(pad_to_common_shape([frame for _, frame in valid]), threshold)
            inference_ms = (time.perf_counter() - started) * 1000
            for (index, frame), result in zip(valid, results, strict=True):
                outcomes[index].boxes = self._boxes(result, frame.shape[1], frame.shape[0])
        return BatchResult(outcomes, len(valid), preprocess_ms, inference_ms)

    def _boxes(self, result: Any, width: int, height: int) -> list[Box]:
        """Convert one Ultralytics result into ``Box`` objects clipped to the frame."""
        if result.boxes is None or not len(result.boxes):
            return []
        xyxy = result.boxes.xyxy.cpu().numpy()
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        return [
            Box(int(c), self.class_names[int(c)], float(s), *map(float, xy))
            for xy, s, c in zip(xyxy, scores, classes, strict=True)
        ]

    def predict(self, image_bytes: bytes, conf: float | None = None) -> DetectionResult:
        """Single-frame API used by the Lab 1 ``Detect`` RPC.

        Raises:
            InvalidImageError: If the frame is invalid.
        """
        decode_image(image_bytes)  # raise the precise error type for Detect
        batch = self.predict_batch([image_bytes], conf)
        outcome = batch.outcomes[0]
        return DetectionResult(outcome.boxes, outcome.width, outcome.height, batch.inference_ms)


def pad_to_common_shape(images: list[np.ndarray]) -> list[np.ndarray]:
    """Pad frames (right and bottom, grey) to the largest height and width in the batch.

    Ultralytics letterboxes a batch to a tight rectangle (e.g. 960x544) only
    when every frame has the same shape; otherwise it pads all of them to a
    960x960 square, which costs ~50% more compute. Two cameras that differ by a
    single pixel are enough to trigger that. Padding at the right/bottom keeps
    box coordinates valid in the original frame; boxes are clipped afterwards.

    Args:
        images: BGR frames.

    Returns:
        Frames of identical shape (the input list when they already match).
    """
    if len({img.shape for img in images}) <= 1:
        return images
    height = max(img.shape[0] for img in images)
    width = max(img.shape[1] for img in images)
    return [
        cv2.copyMakeBorder(
            img,
            0,
            height - img.shape[0],
            0,
            width - img.shape[1],
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        for img in images
    ]


def benchmark_candidate(candidate: ModelCandidate, imgsz: int, batch: int, runs: int = 3) -> float:
    """Median latency (ms) of one candidate on a dummy batch."""
    detector = AcceleratedDetector(candidate, imgsz=imgsz, warmup=True)
    frames = [np.zeros((imgsz, imgsz, 3), np.uint8)] * batch
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        detector._run(frames, detector.conf)  # noqa: SLF001 - internal timing
        timings.append((time.perf_counter() - started) * 1000)
    return float(np.median(timings))


def select_model(models_dir: Path = DEFAULT_MODELS_DIR) -> ModelCandidate:
    """Choose the model to serve (see module docstring).

    Args:
        models_dir: Folder with the models.

    Returns:
        The selected candidate.

    Raises:
        FileNotFoundError: If no runnable model exists.
    """
    forced = os.getenv("MODEL_PATH")
    if forced:
        return describe(Path(forced))
    candidates = discover_candidates(models_dir)
    if not candidates:
        raise FileNotFoundError(f"no runnable model found in {models_dir}")
    if os.getenv("MODEL_SELECT", "priority") == "benchmark" and len(candidates) > 1:
        timings = {c: benchmark_candidate(c, DEFAULT_IMGSZ, batch=4) for c in candidates}
        for cand, ms in timings.items():
            logger.info("startup benchmark %s: %.1f ms / batch of 4", cand.path.name, ms)
        return min(timings, key=timings.__getitem__)
    return candidates[0]


def load_best_detector(models_dir: Path = DEFAULT_MODELS_DIR) -> AcceleratedDetector:
    """Select and load the fastest available model."""
    candidate = select_model(models_dir)
    logger.info(
        "selected %s (runtime=%s, precision=%s)",
        candidate.path.name,
        candidate.runtime,
        candidate.precision,
    )
    return AcceleratedDetector(candidate)
