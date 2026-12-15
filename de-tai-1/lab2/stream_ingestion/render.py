"""Video renderer (thread 3) and the live web dashboard.

The renderer takes ``Prediction`` items from queue 2, draws the boxes,
writes one annotated ``.mp4`` per camera (optional) and keeps the latest
annotated frame of each camera for the browser dashboard at
``http://host:<port>/``:

* ``/``                 the dashboard (``ui.html``, no external assets)
* ``/stats``            JSON polled by the dashboard every second
* ``/frame/<camera>``   latest annotated JPEG (the dashboard polls it)
* ``/stream/<camera>``  MJPEG stream of the annotated frames
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from stream_ingestion.ingest import LatestQueue, Prediction, Stats

logger = logging.getLogger("stream_ingestion.render")

#: BGR colour per class name (unknown classes are grey); same palette as the dashboard.
COLORS: dict[str, tuple[int, int, int]] = {
    "prohibitory": (68, 68, 239),  # #ef4444
    "danger": (11, 158, 245),  # #f59e0b
    "mandatory": (246, 130, 59),  # #3b82f6
    "other": (94, 197, 34),  # #22c55e
}

#: Dashboard page, served as-is at ``/``.
UI_PAGE = Path(__file__).with_name("ui.html")
#: Events kept for the dashboard's detection log.
MAX_EVENTS = 40


def draw_detections(
    image: np.ndarray, response: Any, round_trip_ms: float = 0.0, status_bar: bool = True
) -> np.ndarray:
    """Return a copy of ``image`` with boxes, labels and (optionally) a status line.

    Args:
        image: The frame that was sent to the server (same coordinates).
        response: ``DetectionResponse`` for that frame.
        round_trip_ms: Client-side latency shown in the status line.
        status_bar: Draw the black status line (used in the MP4 files; the web
            dashboard shows the same numbers next to the video instead).

    Returns:
        The annotated frame.
    """
    canvas = image.copy()
    for det in response.detections:
        color = COLORS.get(det.class_name, (160, 160, 160))
        p1 = (int(det.box.x1), int(det.box.y1))
        p2 = (int(det.box.x2), int(det.box.y2))
        cv2.rectangle(canvas, p1, p2, color, 2, cv2.LINE_AA)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, p1[1] - th - 8)
        cv2.rectangle(canvas, (p1[0] - 1, top), (p1[0] + tw + 8, top + th + 8), color, -1)
        cv2.putText(
            canvas,
            label,
            (p1[0] + 4, top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if not status_bar:
        return canvas
    status = (
        f"{response.camera_id} #{response.frame_id}  {len(response.detections)} signs  "
        f"model {response.inference_ms:.0f} ms  round-trip {round_trip_ms:.0f} ms"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(
        canvas, status, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )
    return canvas


class Renderer(threading.Thread):
    """Consumes queue 2: draws results, records videos, feeds the web UI."""

    def __init__(
        self,
        in_queue: LatestQueue[Prediction],
        stop_event: threading.Event,
        stats: Stats,
        output_dir: str | None = None,
        ui_port: int | None = None,
        video_fps: float = 5.0,
        ui_title: str | None = None,
        ui_subtitle: str | None = None,
    ) -> None:
        """Configure outputs.

        Args:
            in_queue: Queue 2.
            stop_event: Set to stop all threads.
            stats: Shared counters.
            output_dir: Folder for ``<camera>.mp4`` files (``None`` = no files).
            ui_port: Port of the MJPEG web UI (``None`` = no UI).
            video_fps: Frame rate written in the output videos.
            ui_title: Dashboard title (default: ``UI_TITLE`` env or the page default).
            ui_subtitle: Dashboard subtitle (default: ``UI_SUBTITLE`` env).
        """
        super().__init__(name="renderer", daemon=True)
        self.in_queue = in_queue
        self.stop_event = stop_event
        self.stats = stats
        self.output_dir = Path(output_dir) if output_dir else None
        self.video_fps = video_fps
        self.writers: dict[str, cv2.VideoWriter] = {}
        self.latest: dict[str, bytes] = {}
        self.latest_lock = threading.Lock()
        self.last_detections: dict[str, list[dict[str, Any]]] = {}
        self.cameras: dict[str, dict[str, Any]] = {}
        self.class_counts: dict[str, int] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=MAX_EVENTS)
        self.model_version = ""
        self.started = time.time()
        self.meta = {
            "title": ui_title or os.getenv("UI_TITLE", ""),
            "subtitle": ui_subtitle or os.getenv("UI_SUBTITLE", ""),
        }
        self.http: ThreadingHTTPServer | None = None
        if ui_port:
            self.http = ThreadingHTTPServer(("0.0.0.0", ui_port), _make_handler(self))
            threading.Thread(target=self.http.serve_forever, name="ui-http", daemon=True).start()
            logger.info("web UI on http://localhost:%d/", ui_port)

    def _write_video(self, camera_id: str, image: np.ndarray) -> None:
        """Append a frame to the camera's output video."""
        if self.output_dir is None:
            return
        writer = self.writers.get(camera_id)
        if writer is None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            height, width = image.shape[:2]
            path = self.output_dir / f"{camera_id}.mp4"
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(path), fourcc, self.video_fps, (width, height))
            self.writers[camera_id] = writer
            logger.info("[%s] recording to %s", camera_id, path)
        writer.write(image)

    def handle(self, prediction: Prediction) -> np.ndarray:
        """Render one prediction and publish it to every output."""
        response = prediction.response
        clean = draw_detections(
            prediction.frame.image, response, prediction.round_trip_ms, status_bar=False
        )
        annotated = clean
        if self.output_dir is not None:
            annotated = draw_detections(
                prediction.frame.image, response, prediction.round_trip_ms, status_bar=True
            )
            self._write_video(response.camera_id, annotated)
        ok, jpeg = cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, 82])
        detections = [
            {"class": d.class_name, "conf": round(d.confidence, 3)} for d in response.detections
        ]
        with self.latest_lock:
            if ok:
                self.latest[response.camera_id] = jpeg.tobytes()
            self.last_detections[response.camera_id] = detections
            self._update_camera(response, detections, prediction.round_trip_ms)
        self.stats.inc("rendered")
        if detections:
            logger.info(
                "[%s] frame %d: %s (model %.0f ms, round-trip %.0f ms)",
                response.camera_id,
                response.frame_id,
                ", ".join(f"{d['class']}:{d['conf']:.2f}" for d in detections),
                response.inference_ms,
                prediction.round_trip_ms,
            )
        return annotated

    def _update_camera(
        self, response: Any, detections: list[dict[str, Any]], round_trip_ms: float
    ) -> None:
        """Update the dashboard data of one camera (caller holds ``latest_lock``).

        A sign counts as *spotted* when its class appears on a camera that did not
        show that class in the previous frame, so a sign visible for 50 frames is
        logged once.
        """
        now = time.time()
        cam = self.cameras.get(response.camera_id)
        if cam is None:
            cam = self.cameras[response.camera_id] = {"fps": 0.0, "classes": set(), "frames": 0}
        else:
            gap = now - cam["updated"]
            if gap > 0:
                rate = 1.0 / gap
                cam["fps"] = rate if cam["frames"] < 2 else 0.8 * cam["fps"] + 0.2 * rate
        best: dict[str, float] = {}
        for det in detections:
            best[det["class"]] = max(best.get(det["class"], 0.0), det["conf"])
        for name in sorted(set(best) - cam["classes"]):
            self.class_counts[name] = self.class_counts.get(name, 0) + 1
            self.events.appendleft(
                {"t": now, "camera": response.camera_id, "class": name, "conf": best[name]}
            )
        cam.update(
            classes=set(best),
            frames=cam["frames"] + 1,
            updated=now,
            frame_id=response.frame_id,
            model_ms=round(response.inference_ms, 1),
            round_trip_ms=round(round_trip_ms, 1),
        )
        if response.model_version:
            self.model_version = response.model_version

    def run(self) -> None:
        """Render until stopped."""
        while not self.stop_event.is_set():
            prediction = self.in_queue.get()
            if prediction is not None:
                self.handle(prediction)

    def close(self) -> None:
        """Finish video files and stop the web server."""
        for writer in self.writers.values():
            writer.release()
        if self.http is not None:
            self.http.shutdown()
            self.http.server_close()

    def frame_for(self, camera_id: str) -> bytes | None:
        """Latest annotated JPEG of ``camera_id``."""
        with self.latest_lock:
            return self.latest.get(camera_id)

    def status(self) -> dict[str, Any]:
        """Data served at ``/stats`` (polled by the dashboard)."""
        now = time.time()
        with self.latest_lock:
            cameras = {
                cam_id: {
                    "updated": cam["updated"],
                    "fps": round(cam["fps"] if now - cam["updated"] < 3 else 0.0, 2),
                    "frame_id": cam["frame_id"],
                    "model_ms": cam["model_ms"],
                    "round_trip_ms": cam["round_trip_ms"],
                    "detections": self.last_detections.get(cam_id, []),
                }
                for cam_id, cam in self.cameras.items()
            }
            class_counts = dict(self.class_counts)
            events = list(self.events)
        return {
            "now": now,
            "uptime_s": round(now - self.started, 1),
            "meta": self.meta,
            "model_version": self.model_version,
            "cameras": cameras,
            "class_counts": class_counts,
            "events": events,
            "counters": self.stats.snapshot(),
        }


def _make_handler(renderer: Renderer) -> type[BaseHTTPRequestHandler]:
    """Build the HTTP handler class bound to ``renderer``."""

    class Handler(BaseHTTPRequestHandler):
        """Serves the HTML page, MJPEG streams and JSON stats."""

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D102 - silence access log
            return

        def do_GET(self) -> None:  # noqa: N802 - name fixed by http.server
            """Route GET requests."""
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", UI_PAGE.read_bytes())
            elif self.path == "/stats":
                self._send(200, "application/json", json.dumps(renderer.status()).encode())
            elif self.path.startswith("/frame/"):
                jpeg = renderer.frame_for(self.path.removeprefix("/frame/"))
                if jpeg is None:
                    self._send(404, "text/plain", b"no frame yet")
                else:
                    # a new JPEG object per rendered frame: its id tells the page it changed
                    self._send(200, "image/jpeg", jpeg, {"X-Frame-Id": str(id(jpeg))})
            elif self.path.startswith("/stream/"):
                self._stream(self.path.removeprefix("/stream/"))
            else:
                self._send(404, "text/plain", b"not found")

        def _send(
            self,
            code: int,
            content_type: str,
            body: bytes,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(code)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, camera_id: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last: bytes | None = None
            try:
                while not renderer.stop_event.is_set():
                    jpeg = renderer.frame_for(camera_id)
                    if jpeg is not None and jpeg is not last:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode()
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                        last = jpeg
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler
