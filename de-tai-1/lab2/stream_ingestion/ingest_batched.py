r"""Multi-stream ingestion with client-side batching (Task 4).

Pipeline (extends the Lab 1 thread design)::

    cam1 ─ FrameReceiver ─┐  BatchBuffer (per-camera ring buffers)
    cam2 ─ FrameReceiver ─┤
     ...                  ├─► collect(max_batch, max_wait) ─► BatchDispatcher ─► DetectBatch
    cam8 ─ FrameReceiver ─┘  round-robin across cameras        (thread 2)   │
                                                                             │ split per frame
                                                     Renderer ◄──────────────┘ queue 2 (thread 3)

* **Virtual cameras.** ``--cameras 8 --video demo.mp4`` opens the same video 8
  times, each starting at a different offset, so every channel shows different
  frames. Real RTSP/file sources can be given with ``--source`` as in Lab 1.
* **BatchBuffer.** Each camera has its own small ring buffer (old frames are
  dropped, never queued forever). ``collect`` returns as soon as ``max_batch``
  frames are waiting, or after ``max_wait_ms`` from the first waiting frame,
  whichever comes first. Frames are taken round-robin so a fast camera cannot
  starve the others.
* **BatchDispatcher.** Sends one ``DetectBatch`` per collected batch and splits
  the answer back into per-frame predictions for the renderer.

Run::

    python -m stream_ingestion.ingest_batched --cameras 8 --video data/demo/demo.mp4 \
        --batch-size 8 --max-wait-ms 50 --fps 5 --ui-port 8080
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import grpc
import numpy as np

from protos import detector_pb2, detector_pb2_grpc
from stream_ingestion.ingest import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_WIDTH,
    Frame,
    FrameReceiver,
    LatestQueue,
    Prediction,
    Stats,
    parse_sources,
)

logger = logging.getLogger("stream_ingestion.batched")

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
MAX_WAIT_MS = float(os.getenv("MAX_WAIT_MS", "50"))
NUM_VIRTUAL_CAMERAS = int(os.getenv("NUM_CAMERAS", "8"))
DEFAULT_TARGET = os.getenv("INFERENCE_TARGET", "localhost:50051")


# ------------------------------------------------------------ virtual cameras
class OffsetCapture:
    """``cv2.VideoCapture`` that starts at a frame offset (a virtual camera)."""

    def __init__(self, path: str, start_frame: int) -> None:
        """Open ``path`` and seek to ``start_frame``."""
        self.capture = cv2.VideoCapture(path)
        total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0 and start_frame:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame % total)

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the OpenCV API
        """Whether the video could be opened."""
        return self.capture.isOpened()

    def read(self) -> tuple[bool, Any]:
        """Read the next frame; at the end of the video wrap to frame 0 (endless camera)."""
        ok, frame = self.capture.read()
        if not ok and self.capture.isOpened():
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
        return ok, frame

    def release(self) -> None:
        """Close the video."""
        self.capture.release()


def virtual_camera_sources(video: str, count: int) -> dict[str, str]:
    """Build ``count`` virtual cameras from one video with evenly spread offsets.

    The offset is encoded in the source string as ``path@start_frame``.

    Args:
        video: Path to a video file.
        count: Number of cameras.

    Returns:
        ``{camera_id: "video@offset"}``.
    """
    capture = cv2.VideoCapture(video)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    if total <= 0:
        raise FileNotFoundError(f"cannot read video {video}")
    step = max(1, total // count)
    return {f"cam{i + 1}": f"{video}@{i * step}" for i in range(count)}


def open_source(source: str | int) -> Any:
    """Capture factory: ``path@offset`` opens a virtual camera, anything else OpenCV."""
    if isinstance(source, str) and "@" in source and "://" not in source:
        path, _, offset = source.rpartition("@")
        if offset.isdigit():
            return OffsetCapture(path, int(offset))
    return cv2.VideoCapture(source)


# --------------------------------------------------------------- the buffer
class BatchBuffer:
    """Per-camera ring buffers drained in round-robin batches."""

    def __init__(self, per_camera: int = 2, stats: Stats | None = None) -> None:
        """Create an empty buffer.

        Args:
            per_camera: Frames kept per camera; older ones are dropped.
            stats: Optional counters (``buffer_dropped``).
        """
        self.per_camera = per_camera
        self.stats = stats
        self._queues: dict[str, deque[Frame]] = {}
        self._order: list[str] = []
        self._cursor = 0
        self._first_arrival: float | None = None
        self._cond = threading.Condition()

    def put(self, frame: Frame) -> None:
        """Add a frame (drops the camera's oldest frame when its buffer is full)."""
        with self._cond:
            queue = self._queues.get(frame.camera_id)
            if queue is None:
                queue = self._queues[frame.camera_id] = deque()
                self._order.append(frame.camera_id)
            if len(queue) >= self.per_camera:
                queue.popleft()
                if self.stats:
                    self.stats.inc("buffer_dropped")
            queue.append(frame)
            if self._first_arrival is None:
                self._first_arrival = time.monotonic()
            self._cond.notify_all()

    def __len__(self) -> int:
        """Number of frames currently waiting."""
        with self._cond:
            return self._pending()

    def _pending(self) -> int:
        return sum(len(q) for q in self._queues.values())

    def collect(
        self, max_batch: int, max_wait_ms: float, stop: threading.Event | None = None
    ) -> list[Frame]:
        """Wait for a batch and return it.

        Returns when ``max_batch`` frames are waiting, or ``max_wait_ms`` after
        the first waiting frame arrived, or (with an empty list) when ``stop``
        is set.

        Args:
            max_batch: Largest batch to return.
            max_wait_ms: Longest time the oldest frame may wait.
            stop: Optional event that aborts the wait.

        Returns:
            Up to ``max_batch`` frames, taken round-robin across cameras.
        """
        with self._cond:
            while self._pending() == 0:
                if stop is not None and stop.is_set():
                    return []
                self._cond.wait(timeout=0.1)
            while self._pending() < max_batch:
                assert self._first_arrival is not None
                remaining = max_wait_ms / 1000 - (time.monotonic() - self._first_arrival)
                if remaining <= 0 or (stop is not None and stop.is_set()):
                    break
                self._cond.wait(timeout=remaining)
            batch = self._take(max_batch)
            self._first_arrival = time.monotonic() if self._pending() else None
            return batch

    def _take(self, max_batch: int) -> list[Frame]:
        """Pop up to ``max_batch`` frames, one camera at a time (round-robin)."""
        batch: list[Frame] = []
        cameras = self._order
        while len(batch) < max_batch and self._pending():
            camera = cameras[self._cursor % len(cameras)]
            self._cursor += 1
            queue = self._queues[camera]
            if queue:
                batch.append(queue.popleft())
        return batch


# ------------------------------------------------------------ the dispatcher
@dataclass
class BatchStats:
    """Latency and size statistics of sent batches."""

    sizes: list[int]
    round_trip_ms: list[float]
    frame_age_ms: list[float]

    @classmethod
    def empty(cls) -> BatchStats:
        """Create empty statistics."""
        return cls([], [], [])

    def summary(self) -> dict[str, float]:
        """Average batch size, round-trip and end-to-end latency percentiles."""
        if not self.sizes:
            return {}
        return {
            "batches": len(self.sizes),
            "avg_batch_size": round(float(np.mean(self.sizes)), 2),
            "round_trip_p50_ms": round(float(np.percentile(self.round_trip_ms, 50)), 1),
            "round_trip_p95_ms": round(float(np.percentile(self.round_trip_ms, 95)), 1),
            "frame_latency_p50_ms": round(float(np.percentile(self.frame_age_ms, 50)), 1),
            "frame_latency_p95_ms": round(float(np.percentile(self.frame_age_ms, 95)), 1),
        }


def to_detection_response(
    result: detector_pb2.FrameResult, inference_ms: float, model_version: str
) -> detector_pb2.DetectionResponse:
    """Turn a ``FrameResult`` into the Lab 1 response type used by the renderer."""
    return detector_pb2.DetectionResponse(
        camera_id=result.camera_id,
        frame_id=result.frame_id,
        timestamp_ms=result.timestamp_ms,
        detections=result.detections,
        image_width=result.image_width,
        image_height=result.image_height,
        inference_ms=inference_ms,
        model_version=model_version,
    )


class BatchDispatcher(threading.Thread):
    """Collects batches from the buffer and sends them with ``DetectBatch``."""

    _ids = itertools.count(1)

    def __init__(
        self,
        buffer: BatchBuffer,
        out_queue: LatestQueue[Prediction] | None,
        stop_event: threading.Event,
        stats: Stats,
        batch_stats: BatchStats,
        stub: detector_pb2_grpc.ObjectDetectorStub,
        batch_size: int = BATCH_SIZE,
        max_wait_ms: float = MAX_WAIT_MS,
        timeout_s: float = 30.0,
        wait_for_ready: bool = True,
    ) -> None:
        """Configure the dispatcher.

        Args:
            buffer: Shared ``BatchBuffer``.
            out_queue: Queue 2 for the renderer (``None`` = discard results).
            stop_event: Set to stop all threads.
            stats: Shared counters.
            batch_stats: Shared latency statistics.
            stub: gRPC stub (channels are thread-safe and multiplexed).
            batch_size: Largest batch to send.
            max_wait_ms: Longest wait for a batch to fill.
            timeout_s: Deadline of each call.
            wait_for_ready: Wait for the server instead of failing at once.
        """
        super().__init__(name=f"dispatcher-{next(self._ids)}", daemon=True)
        self.buffer = buffer
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.stats = stats
        self.batch_stats = batch_stats
        self.stub = stub
        self.batch_size = batch_size
        self.max_wait_ms = max_wait_ms
        self.timeout_s = timeout_s
        self.wait_for_ready = wait_for_ready
        self.busy = False

    def send(self, frames: list[Frame]) -> detector_pb2.BatchResponse | None:
        """Send one batch; return the response or ``None`` on RPC failure."""
        request = detector_pb2.BatchRequest(
            batch_id=f"{self.name}-{int(time.time() * 1000)}",
            frames=[
                detector_pb2.FrameRequest(
                    image=f.jpeg,
                    camera_id=f.camera_id,
                    frame_id=f.frame_id,
                    timestamp_ms=f.timestamp_ms,
                )
                for f in frames
            ],
        )
        kwargs: dict[str, Any] = {"timeout": self.timeout_s}
        if self.wait_for_ready:
            kwargs["wait_for_ready"] = True
        started = time.perf_counter()
        try:
            response = self.stub.DetectBatch(request, **kwargs)
        except grpc.RpcError as exc:
            self.stats.inc(f"rpc_error_{exc.code().name.lower()}")
            logger.warning("batch of %d failed: %s %s", len(frames), exc.code().name, exc.details())
            return None
        round_trip = (time.perf_counter() - started) * 1000
        now_ms = time.time() * 1000
        self.batch_stats.sizes.append(len(frames))
        self.batch_stats.round_trip_ms.append(round_trip)
        self.batch_stats.frame_age_ms.extend(now_ms - f.timestamp_ms for f in frames)
        self.stats.inc("batches")
        self.stats.inc("predictions", len(frames))
        if self.out_queue is not None:
            for frame, result in zip(frames, response.results, strict=True):
                if result.status != detector_pb2.FRAME_OK:
                    self.stats.inc("invalid_frames")
                    continue
                det = to_detection_response(result, response.inference_ms, response.model_version)
                self.out_queue.put(Prediction(frame, det, round_trip))
        return response

    def run(self) -> None:
        """Collect and send batches until stopped."""
        while not self.stop_event.is_set():
            frames = self.buffer.collect(self.batch_size, self.max_wait_ms, self.stop_event)
            if not frames:
                continue
            self.busy = True
            try:
                self.send(frames)
            finally:
                self.busy = False


# ---------------------------------------------------------------- pipeline
@dataclass
class BatchedConfig:
    """Options of the batched pipeline."""

    sources: dict[str, str]
    target: str = DEFAULT_TARGET
    batch_size: int = BATCH_SIZE
    max_wait_ms: float = MAX_WAIT_MS
    dispatchers: int = 1
    target_fps: float = 5.0
    max_width: int = DEFAULT_MAX_WIDTH
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    loop_video: bool = True
    per_camera_buffer: int = 2
    output_dir: str | None = None
    ui_port: int | None = None
    max_seconds: float | None = None


class BatchedPipeline:
    """Wires N camera receivers, the batch buffer, dispatchers and the renderer."""

    def __init__(self, config: BatchedConfig, channel: grpc.Channel | None = None) -> None:
        """Build all threads (nothing starts yet).

        Args:
            config: Pipeline options.
            channel: Existing gRPC channel (tests); created from ``target`` otherwise.
        """
        from stream_ingestion.render import Renderer

        self.config = config
        self.camera_stop = threading.Event()  # stops the receivers (producers)
        self.stop_event = threading.Event()  # stops dispatchers and renderer
        self.stats = Stats()
        self.batch_stats = BatchStats.empty()
        self.buffer = BatchBuffer(config.per_camera_buffer, self.stats)
        self.results: LatestQueue[Prediction] = LatestQueue(64, self.stats, "queue2")
        self.channel = channel or grpc.insecure_channel(
            config.target, options=[("grpc.max_send_message_length", 64 * 1024 * 1024)]
        )
        stub = detector_pb2_grpc.ObjectDetectorStub(self.channel)
        self.receivers = [
            FrameReceiver(
                camera_id,
                source,
                self.buffer,  # type: ignore[arg-type] - same put() interface as LatestQueue
                self.camera_stop,
                self.stats,
                max_width=config.max_width,
                jpeg_quality=config.jpeg_quality,
                target_fps=config.target_fps,
                loop_video=config.loop_video,
                capture_factory=open_source,
            )
            for camera_id, source in config.sources.items()
        ]
        self.dispatchers = [
            BatchDispatcher(
                self.buffer,
                self.results,
                self.stop_event,
                self.stats,
                self.batch_stats,
                stub,
                batch_size=config.batch_size,
                max_wait_ms=config.max_wait_ms,
            )
            for _ in range(config.dispatchers)
        ]
        self.renderer = Renderer(
            self.results,
            self.stop_event,
            self.stats,
            output_dir=config.output_dir,
            ui_port=config.ui_port,
            ui_subtitle="Lab 2 · compiled YOLO26n · client-side batching · DetectBatch gRPC",
        )

    def run(self) -> dict[str, Any]:
        """Run until the sources end, ``max_seconds`` passes or Ctrl-C.

        Returns:
            Counters plus batch statistics and measured throughput.
        """
        threads = [*self.receivers, *self.dispatchers, self.renderer]
        for thread in threads:
            thread.start()
        started = time.monotonic()
        try:
            while any(r.is_alive() for r in self.receivers):
                if self.config.max_seconds and time.monotonic() - started > self.config.max_seconds:
                    break
                time.sleep(0.2)
            self.camera_stop.set()  # stop producing, then drain what is buffered
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and (
                len(self.buffer) or any(d.busy for d in self.dispatchers) or self.results.qsize()
            ):
                time.sleep(0.05)
            time.sleep(0.3)
        except KeyboardInterrupt:
            logger.info("interrupted")
        finally:
            elapsed = time.monotonic() - started
            self.camera_stop.set()
            self.stop_event.set()
            for thread in threads:
                thread.join(timeout=5)
            self.channel.close()
            self.renderer.close()
        summary: dict[str, Any] = dict(self.stats.snapshot())
        summary.update(self.batch_stats.summary())
        summary["seconds"] = round(elapsed, 2)
        summary["throughput_fps"] = round(summary.get("predictions", 0) / max(elapsed, 1e-6), 2)
        logger.info("batched pipeline finished: %s", summary)
        return summary


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Multi-camera batched ingestion")
    parser.add_argument("--source", action="append", default=[], help="real source, repeatable")
    parser.add_argument("--video", default=os.getenv("VIRTUAL_VIDEO", "data/demo/demo.mp4"))
    parser.add_argument("--cameras", type=int, default=NUM_VIRTUAL_CAMERAS)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-wait-ms", type=float, default=MAX_WAIT_MS)
    parser.add_argument("--dispatchers", type=int, default=int(os.getenv("DISPATCHERS", "1")))
    parser.add_argument("--fps", type=float, default=float(os.getenv("TARGET_FPS", "5")))
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--output-dir", default=os.getenv("OUTPUT_DIR") or None)
    parser.add_argument("--ui-port", type=int, default=int(os.getenv("UI_PORT", "0")) or None)
    args = parser.parse_args()

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(threadName)s: %(message)s",
    )
    raw = args.source or [s for s in os.getenv("SOURCES", "").split(",") if s]
    sources = parse_sources(raw) if raw else virtual_camera_sources(args.video, args.cameras)
    logger.info("cameras: %s", sources)
    summary = BatchedPipeline(
        BatchedConfig(
            sources=sources,
            target=args.target,
            batch_size=args.batch_size,
            max_wait_ms=args.max_wait_ms,
            dispatchers=args.dispatchers,
            target_fps=args.fps,
            output_dir=args.output_dir,
            ui_port=args.ui_port,
            max_seconds=args.max_seconds,
        )
    ).run()
    print(summary)


if __name__ == "__main__":
    main()
