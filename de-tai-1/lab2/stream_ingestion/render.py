"""Video renderer (thread 3) and a tiny MJPEG web UI.

The renderer takes ``Prediction`` items from queue 2, draws the boxes,
writes one annotated ``.mp4`` per camera (optional) and keeps the latest
annotated frame of each camera for the browser UI at ``http://host:<port>/``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from stream_ingestion.ingest import LatestQueue, Prediction, Stats

logger = logging.getLogger("stream_ingestion.render")

#: BGR colour per class name (unknown classes are grey).
COLORS: dict[str, tuple[int, int, int]] = {
    "prohibitory": (40, 40, 220),
    "danger": (0, 165, 255),
    "mandatory": (220, 120, 20),
    "other": (60, 180, 60),
}


def draw_detections(image: np.ndarray, response: Any, round_trip_ms: float = 0.0) -> np.ndarray:
    """Return a copy of ``image`` with boxes, labels and a status line.

    Args:
        image: The frame that was sent to the server (same coordinates).
        response: ``DetectionResponse`` for that frame.
        round_trip_ms: Client-side latency shown in the status line.

    Returns:
        The annotated frame.
    """
    canvas = image.copy()
    for det in response.detections:
        color = COLORS.get(det.class_name, (160, 160, 160))
        p1 = (int(det.box.x1), int(det.box.y1))
        p2 = (int(det.box.x2), int(det.box.y2))
        cv2.rectangle(canvas, p1, p2, color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, p1[1] - th - 6)
        cv2.rectangle(canvas, (p1[0], top), (p1[0] + tw + 4, top + th + 6), color, -1)
        cv2.putText(
            canvas,
            label,
            (p1[0] + 2, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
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
    ) -> None:
        """Configure outputs.

        Args:
            in_queue: Queue 2.
            stop_event: Set to stop all threads.
            stats: Shared counters.
            output_dir: Folder for ``<camera>.mp4`` files (``None`` = no files).
            ui_port: Port of the MJPEG web UI (``None`` = no UI).
            video_fps: Frame rate written in the output videos.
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
        annotated = draw_detections(prediction.frame.image, response, prediction.round_trip_ms)
        self._write_video(response.camera_id, annotated)
        ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        detections = [
            {"class": d.class_name, "conf": round(d.confidence, 3)} for d in response.detections
        ]
        with self.latest_lock:
            if ok:
                self.latest[response.camera_id] = jpeg.tobytes()
            self.last_detections[response.camera_id] = detections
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
        """Data served at ``/stats``."""
        with self.latest_lock:
            cameras = sorted(self.latest)
            last = dict(self.last_detections)
        return {"cameras": cameras, "last_detections": last, "counters": self.stats.snapshot()}


_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Traffic sign detection</title>
<style>body{{font-family:system-ui;background:#111;color:#eee;margin:20px}}
.grid{{display:flex;flex-wrap:wrap;gap:16px}}figure{{margin:0}}
img{{max-width:640px;border:1px solid #444}}
pre{{background:#222;padding:8px}}</style></head><body>
<h2>Traffic sign detection – live cameras</h2><div class="grid">{cams}</div>
<h3>Stats</h3><pre id="s"></pre><script>
async function r(){{try{{const x=await fetch('/stats');document.getElementById('s').textContent=
JSON.stringify(await x.json(),null,2)}}catch(e){{}}}}
setInterval(r,1000);r();</script></body></html>"""


def _make_handler(renderer: Renderer) -> type[BaseHTTPRequestHandler]:
    """Build the HTTP handler class bound to ``renderer``."""

    class Handler(BaseHTTPRequestHandler):
        """Serves the HTML page, MJPEG streams and JSON stats."""

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D102 - silence access log
            return

        def do_GET(self) -> None:  # noqa: N802 - name fixed by http.server
            """Route GET requests."""
            if self.path == "/":
                cams = (
                    "".join(
                        f'<figure><figcaption>{c}</figcaption><img src="/stream/{c}"></figure>'
                        for c in renderer.status()["cameras"]
                    )
                    or "<p>Waiting for frames… reload in a few seconds.</p>"
                )
                self._send(200, "text/html; charset=utf-8", _PAGE.format(cams=cams).encode())
            elif self.path == "/stats":
                self._send(200, "application/json", json.dumps(renderer.status()).encode())
            elif self.path.startswith("/stream/"):
                self._stream(self.path.removeprefix("/stream/"))
            else:
                self._send(404, "text/plain", b"not found")

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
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
