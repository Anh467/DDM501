r"""StreamIngestion service: IP-camera frames -> gRPC inference -> rendered results.

Three kinds of threads connected by two bounded queues::

    camera 1 ─┐  FrameReceiver (thread 1, one per camera)
    camera 2 ─┼─ decode -> downscale -> JPEG ──► queue 1 (frames)
    camera 3 ─┘                                   │
                 PredictionWorker (thread 2) ◄────┘
                 gRPC ObjectDetector.Detect ──► queue 2 (frame + prediction)
                                                  │
                 Renderer (thread 3) ◄────────────┘
                 draw boxes -> annotated video files + MJPEG web UI

Both queues are bounded and drop the *oldest* item when full, so a slow
model never makes the system lag behind the live stream.

Run::

    python -m stream_ingestion.ingest --source cam1=rtsp://host:8554/cam1 \
        --source cam2=videos/drive.mp4 --target localhost:50051 --ui-port 8080
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

import cv2
import grpc
import numpy as np

from protos import detector_pb2, detector_pb2_grpc

logger = logging.getLogger("stream_ingestion")

T = TypeVar("T")
CaptureFactory = Callable[[str], Any]

DEFAULT_TARGET = os.getenv("INFERENCE_TARGET", "localhost:50051")
DEFAULT_MAX_WIDTH = int(os.getenv("FRAME_MAX_WIDTH", "960"))
DEFAULT_JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "80"))
DEFAULT_FPS = float(os.getenv("TARGET_FPS", "5"))


# ------------------------------------------------------------------ data types
@dataclass
class Frame:
    """A downscaled, JPEG-encoded frame ready to be sent."""

    camera_id: str
    frame_id: int
    timestamp_ms: int
    image: np.ndarray  # downscaled BGR frame (kept for rendering)
    jpeg: bytes


@dataclass
class Prediction:
    """A frame together with the server's answer."""

    frame: Frame
    response: detector_pb2.DetectionResponse
    round_trip_ms: float


@dataclass
class Stats:
    """Thread-safe counters shown in the logs and the web UI."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    counters: dict[str, int] = field(default_factory=dict)

    def inc(self, name: str, value: int = 1) -> None:
        """Increase counter ``name`` by ``value``."""
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + value

    def snapshot(self) -> dict[str, int]:
        """Return a copy of all counters."""
        with self.lock:
            return dict(self.counters)


class LatestQueue(Generic[T]):
    """Bounded FIFO queue that drops the oldest item instead of blocking."""

    def __init__(self, maxsize: int, stats: Stats | None = None, name: str = "queue") -> None:
        """Create the queue.

        Args:
            maxsize: Capacity before old items are dropped.
            stats: Optional counters (``<name>_dropped`` is incremented).
            name: Name used in the counters.
        """
        self._queue: queue.Queue[T] = queue.Queue(maxsize=maxsize)
        self._stats = stats
        self._name = name

    def put(self, item: T) -> None:
        """Insert ``item``, discarding the oldest element if the queue is full."""
        while True:
            try:
                self._queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    if self._stats:
                        self._stats.inc(f"{self._name}_dropped")
                except queue.Empty:
                    pass

    def get(self, timeout: float = 0.5) -> T | None:
        """Return the next item, or ``None`` after ``timeout`` seconds."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def qsize(self) -> int:
        """Approximate number of queued items."""
        return self._queue.qsize()


# ------------------------------------------------------------ image helpers
def resize_frame(image: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale ``image`` to ``max_width`` keeping the aspect ratio (never upscales).

    Args:
        image: BGR frame.
        max_width: Target width in pixels.

    Returns:
        The resized frame (or the original if it is already small enough).
    """
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    new_height = max(1, round(height * max_width / width))
    return cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)


def encode_jpeg(image: np.ndarray, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """Compress a BGR frame to JPEG bytes.

    Args:
        image: BGR frame.
        quality: JPEG quality 1-100 (80 keeps signs readable at ~10x smaller size).

    Returns:
        Encoded bytes.

    Raises:
        ValueError: If OpenCV cannot encode the frame.
    """
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buffer.tobytes()


def is_live_source(source: str) -> bool:
    """Tell whether ``source`` is a live stream (reconnect) or a file (end of video).

    A ``path@offset`` virtual-camera source (Lab 2) counts as a file.
    """
    if "://" not in source and "@" in source:
        path, _, offset = source.rpartition("@")
        if offset.isdigit():
            source = path
    return source.isdigit() or "://" in source or not Path(source).exists()


# ----------------------------------------------------------- thread 1: input
class FrameReceiver(threading.Thread):
    """Reads one camera, downsamples, compresses and enqueues its frames."""

    def __init__(
        self,
        camera_id: str,
        source: str,
        out_queue: LatestQueue[Frame],
        stop_event: threading.Event,
        stats: Stats,
        max_width: int = DEFAULT_MAX_WIDTH,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        target_fps: float = DEFAULT_FPS,
        loop_video: bool = False,
        max_reconnects: int | None = None,
        backoff_initial: float = 1.0,
        backoff_max: float = 30.0,
        capture_factory: CaptureFactory = cv2.VideoCapture,
    ) -> None:
        """Configure the receiver.

        Args:
            camera_id: Name sent with every frame.
            source: RTSP/HTTP URL, video file or webcam index.
            out_queue: Queue 1.
            stop_event: Set to stop all threads.
            stats: Shared counters.
            max_width: Downscale width.
            jpeg_quality: JPEG quality.
            target_fps: Frames per second sent to the model (0 = every frame).
            loop_video: Restart video files when they end.
            max_reconnects: Give up after this many failed attempts in a row
                (``None`` = retry forever).
            backoff_initial: First reconnect delay in seconds.
            backoff_max: Upper bound of the exponential backoff.
            capture_factory: Opens a source (``cv2.VideoCapture``; replaceable in tests).
        """
        super().__init__(name=f"receiver-{camera_id}", daemon=True)
        self.camera_id = camera_id
        self.source = source
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.stats = stats
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.min_interval = 1.0 / target_fps if target_fps > 0 else 0.0
        self.loop_video = loop_video
        self.max_reconnects = max_reconnects
        self.backoff_initial = backoff_initial
        self.backoff_max = backoff_max
        self.capture_factory = capture_factory
        self.live = is_live_source(source)
        self.frame_id = 0
        self.failed_attempts = 0
        self.finished_reason = ""

    def _open(self) -> Any | None:
        """Open the source; return the capture or ``None`` on failure."""
        target: str | int = int(self.source) if self.source.isdigit() else self.source
        capture = self.capture_factory(target)
        if capture is not None and capture.isOpened():
            return capture
        if capture is not None:
            capture.release()
        return None

    def _backoff(self) -> bool:
        """Wait before reconnecting. Return ``False`` when retries are exhausted."""
        self.failed_attempts += 1
        self.stats.inc(f"{self.camera_id}_reconnects")
        if self.max_reconnects is not None and self.failed_attempts > self.max_reconnects:
            self.finished_reason = f"gave up after {self.max_reconnects} reconnect attempts"
            logger.error("[%s] %s", self.camera_id, self.finished_reason)
            return False
        delay = min(self.backoff_max, self.backoff_initial * 2 ** (self.failed_attempts - 1))
        logger.warning(
            "[%s] source unavailable, reconnect %d in %.1fs",
            self.camera_id,
            self.failed_attempts,
            delay,
        )
        return not self.stop_event.wait(delay)

    def run(self) -> None:
        """Read until stopped, reconnecting with exponential backoff."""
        last_sent = 0.0
        while not self.stop_event.is_set():
            capture = self._open()
            if capture is None:
                if not self._backoff():
                    return
                continue
            logger.info("[%s] connected to %s", self.camera_id, self.source)
            self.failed_attempts = 0
            try:
                while not self.stop_event.is_set():
                    ok, image = capture.read()
                    if not ok or image is None:
                        break
                    now = time.monotonic()
                    if self.min_interval and now - last_sent < self.min_interval:
                        if not self.live:
                            time.sleep(max(0.0, self.min_interval - (now - last_sent)))
                        else:
                            continue
                    last_sent = time.monotonic()
                    small = resize_frame(image, self.max_width)
                    self.frame_id += 1
                    self.out_queue.put(
                        Frame(
                            camera_id=self.camera_id,
                            frame_id=self.frame_id,
                            timestamp_ms=int(time.time() * 1000),
                            image=small,
                            jpeg=encode_jpeg(small, self.jpeg_quality),
                        )
                    )
                    self.stats.inc(f"{self.camera_id}_frames")
            finally:
                capture.release()
            if self.stop_event.is_set():
                return
            if not self.live and not self.loop_video:
                self.finished_reason = "end of video"
                logger.info("[%s] end of video after %d frames", self.camera_id, self.frame_id)
                return
            if self.live:
                logger.warning("[%s] stream lost", self.camera_id)
                if not self._backoff():
                    return


# ------------------------------------------------------ thread 2: prediction
class PredictionWorker(threading.Thread):
    """Sends frames from queue 1 to the gRPC server and fills queue 2."""

    def __init__(
        self,
        in_queue: LatestQueue[Frame],
        out_queue: LatestQueue[Prediction],
        stop_event: threading.Event,
        stats: Stats,
        target: str = DEFAULT_TARGET,
        timeout_s: float = 10.0,
        channel: grpc.Channel | None = None,
        wait_for_ready: bool = True,
    ) -> None:
        """Create the gRPC channel and stub.

        Args:
            in_queue: Queue 1.
            out_queue: Queue 2.
            stop_event: Set to stop all threads.
            stats: Shared counters.
            target: ``host:port`` of the inference service.
            timeout_s: Deadline of each call.
            channel: Existing channel (tests); created from ``target`` if ``None``.
            wait_for_ready: Wait (up to the deadline) for the server to be
                reachable instead of failing at once. Disable for mock channels.
        """
        super().__init__(name="prediction-worker", daemon=True)
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.stats = stats
        self.timeout_s = timeout_s
        self.wait_for_ready = wait_for_ready
        self.channel = channel or grpc.insecure_channel(
            target,
            options=[
                ("grpc.max_send_message_length", 10 * 1024 * 1024),
                ("grpc.keepalive_time_ms", 30_000),
            ],
        )
        self.stub = detector_pb2_grpc.ObjectDetectorStub(self.channel)
        self.busy = False

    def predict(self, frame: Frame) -> Prediction | None:
        """Send one frame; return ``None`` (and count the error) if the call fails.

        With ``wait_for_ready`` the call waits (up to the deadline) while the
        server is starting or reconnecting instead of failing immediately.
        """
        request = detector_pb2.FrameRequest(
            image=frame.jpeg,
            camera_id=frame.camera_id,
            frame_id=frame.frame_id,
            timestamp_ms=frame.timestamp_ms,
        )
        started = time.perf_counter()
        try:
            if self.wait_for_ready:
                response = self.stub.Detect(request, timeout=self.timeout_s, wait_for_ready=True)
            else:
                response = self.stub.Detect(request, timeout=self.timeout_s)
        except grpc.RpcError as exc:
            code = exc.code()
            self.stats.inc(f"rpc_error_{code.name.lower()}")
            logger.warning(
                "[%s] frame %d: %s %s", frame.camera_id, frame.frame_id, code.name, exc.details()
            )
            return None
        self.stats.inc("predictions")
        return Prediction(frame, response, (time.perf_counter() - started) * 1000)

    def run(self) -> None:
        """Process frames until stopped."""
        while not self.stop_event.is_set():
            frame = self.in_queue.get()
            if frame is None:
                continue
            self.busy = True
            try:
                prediction = self.predict(frame)
                if prediction is not None:
                    self.out_queue.put(prediction)
            finally:
                self.busy = False

    def close(self) -> None:
        """Close the gRPC channel."""
        self.channel.close()


# ---------------------------------------------------------------- pipeline
@dataclass
class PipelineConfig:
    """Options of the whole ingestion pipeline."""

    sources: dict[str, str]
    target: str = DEFAULT_TARGET
    max_width: int = DEFAULT_MAX_WIDTH
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    target_fps: float = DEFAULT_FPS
    loop_video: bool = False
    max_reconnects: int | None = None
    queue_size: int = 8
    output_dir: str | None = None
    ui_port: int | None = None
    max_seconds: float | None = None


class IngestionPipeline:
    """Wires receivers, the prediction worker and the renderer together."""

    def __init__(
        self, config: PipelineConfig, capture_factory: CaptureFactory = cv2.VideoCapture
    ) -> None:
        """Build all threads (nothing starts yet).

        Args:
            config: Pipeline options.
            capture_factory: Opens video sources (replaceable in tests).
        """
        from stream_ingestion.render import Renderer

        self.config = config
        self.stop_event = threading.Event()
        self.stats = Stats()
        self.frames: LatestQueue[Frame] = LatestQueue(config.queue_size, self.stats, "queue1")
        self.results: LatestQueue[Prediction] = LatestQueue(config.queue_size, self.stats, "queue2")
        self.receivers = [
            FrameReceiver(
                camera_id,
                source,
                self.frames,
                self.stop_event,
                self.stats,
                max_width=config.max_width,
                jpeg_quality=config.jpeg_quality,
                target_fps=config.target_fps,
                loop_video=config.loop_video,
                max_reconnects=config.max_reconnects,
                capture_factory=capture_factory,
            )
            for camera_id, source in config.sources.items()
        ]
        self.worker = PredictionWorker(
            self.frames, self.results, self.stop_event, self.stats, target=config.target
        )
        self.renderer = Renderer(
            self.results,
            self.stop_event,
            self.stats,
            output_dir=config.output_dir,
            ui_port=config.ui_port,
        )

    def run(self) -> dict[str, int]:
        """Run until every receiver ends, ``max_seconds`` passes or Ctrl-C.

        Returns:
            Final counters.
        """
        for thread in (*self.receivers, self.worker, self.renderer):
            thread.start()
        started = time.monotonic()
        try:
            while any(r.is_alive() for r in self.receivers):
                if self.config.max_seconds and time.monotonic() - started > self.config.max_seconds:
                    break
                time.sleep(0.2)
            # Let the last frames go through the model and the renderer.
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and (
                self.frames.qsize() or self.worker.busy or self.results.qsize()
            ):
                time.sleep(0.1)
            time.sleep(0.3)  # the renderer finishes the last item it took
        except KeyboardInterrupt:
            logger.info("interrupted")
        finally:
            self.stop_event.set()
            for thread in (*self.receivers, self.worker, self.renderer):
                thread.join(timeout=5)
            self.worker.close()
            self.renderer.close()
        summary = self.stats.snapshot()
        logger.info("pipeline finished: %s", summary)
        return summary


def parse_sources(values: list[str]) -> dict[str, str]:
    """Parse ``--source`` values of the form ``name=url`` or just ``url``.

    Args:
        values: Raw command-line values.

    Returns:
        ``{camera_id: source}``; unnamed sources become ``cam1``, ``cam2``, ...
    """
    sources: dict[str, str] = {}
    for index, value in enumerate(values, start=1):
        name, sep, url = value.partition("=")
        if sep and "://" not in name and "/" not in name:
            sources[name] = url
        else:
            sources[f"cam{index}"] = value
    return sources


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Stream ingestion client")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="camera source, repeatable: name=rtsp://... | video.mp4 | 0 (webcam)",
    )
    parser.add_argument("--target", default=DEFAULT_TARGET, help="inference host:port")
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    parser.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="frames/s per camera")
    parser.add_argument("--loop", action="store_true", help="loop video files")
    parser.add_argument("--max-reconnects", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--output-dir", default=os.getenv("OUTPUT_DIR") or None)
    parser.add_argument(
        "--ui-port", type=int, default=int(os.getenv("UI_PORT", "0")) or None, help="MJPEG web UI"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(threadName)s: %(message)s",
    )
    raw_sources = args.source or [s for s in os.getenv("SOURCES", "").split(",") if s]
    if not raw_sources:
        parser.error("give at least one --source (or set SOURCES)")
    config = PipelineConfig(
        sources=parse_sources(raw_sources),
        target=args.target,
        max_width=args.max_width,
        jpeg_quality=args.jpeg_quality,
        target_fps=args.fps,
        loop_video=args.loop,
        max_reconnects=args.max_reconnects,
        output_dir=args.output_dir,
        ui_port=args.ui_port,
        max_seconds=args.max_seconds,
    )
    IngestionPipeline(config).run()


if __name__ == "__main__":
    main()
