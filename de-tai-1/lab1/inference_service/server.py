"""gRPC ObjectDetectionInference server (port 50051).

Status codes returned by the service:

=====================  ==========================================================
``OK``                 detections returned
``INVALID_ARGUMENT``   empty payload, corrupted bytes, bad image size, bad threshold
``RESOURCE_EXHAUSTED`` message larger than the server limit (raised by gRPC itself)
``INTERNAL``           unexpected model failure
=====================  ==========================================================

The standard ``grpc.health.v1`` service is also exposed, so Docker and
load balancers can probe readiness.

Run::

    python -m inference_service.server            # env: MODEL_PATH, GRPC_PORT, ...
"""

from __future__ import annotations

import logging
import os
import signal
from collections.abc import Iterator
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from inference_service.detector import (
    DetectionResult,
    Detector,
    InvalidImageError,
    YoloDetector,
)
from protos import detector_pb2, detector_pb2_grpc

logger = logging.getLogger("inference_service")

PORT = int(os.getenv("GRPC_PORT", "50051"))
MAX_WORKERS = int(os.getenv("GRPC_MAX_WORKERS", "4"))
#: Largest gRPC message accepted (bytes). Bigger requests get RESOURCE_EXHAUSTED.
MAX_MESSAGE_BYTES = 10 * 1024 * 1024
SERVICE_NAME = detector_pb2.DESCRIPTOR.services_by_name["ObjectDetector"].full_name


def to_response(
    request: detector_pb2.FrameRequest, result: DetectionResult, model_version: str
) -> detector_pb2.DetectionResponse:
    """Convert a ``DetectionResult`` into the protobuf response.

    Args:
        request: The original request (its ids are echoed back).
        result: Model output.
        model_version: Version string of the loaded weights.

    Returns:
        The ``DetectionResponse`` message.
    """
    return detector_pb2.DetectionResponse(
        camera_id=request.camera_id,
        frame_id=request.frame_id,
        timestamp_ms=request.timestamp_ms,
        detections=[
            detector_pb2.Detection(
                class_id=b.class_id,
                class_name=b.class_name,
                confidence=b.confidence,
                box=detector_pb2.BoundingBox(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2),
            )
            for b in result.boxes
        ],
        image_width=result.width,
        image_height=result.height,
        inference_ms=result.inference_ms,
        model_version=model_version,
    )


class ObjectDetectorServicer(detector_pb2_grpc.ObjectDetectorServicer):
    """Implements the ``detector.ObjectDetector`` service."""

    def __init__(self, detector: Detector) -> None:
        """Keep a reference to the loaded detector.

        Args:
            detector: Real ``YoloDetector`` or a test double.
        """
        self.detector = detector

    def _detect(
        self, request: detector_pb2.FrameRequest
    ) -> tuple[detector_pb2.DetectionResponse | None, grpc.StatusCode, str]:
        """Run one detection and translate errors into gRPC status codes."""
        if not 0.0 <= request.conf_threshold < 1.0:
            return None, grpc.StatusCode.INVALID_ARGUMENT, "conf_threshold must be in [0, 1)"
        try:
            result = self.detector.predict(request.image, conf=request.conf_threshold or None)
        except InvalidImageError as exc:
            logger.warning(
                "camera=%s frame=%d rejected: %s", request.camera_id, request.frame_id, exc
            )
            return None, grpc.StatusCode.INVALID_ARGUMENT, str(exc)
        except Exception:  # noqa: BLE001 - never leak a stack trace to the client
            logger.exception("inference failed for camera=%s", request.camera_id)
            return None, grpc.StatusCode.INTERNAL, "inference failed"
        logger.debug(
            "camera=%s frame=%d detections=%d %.1fms",
            request.camera_id,
            request.frame_id,
            len(result.boxes),
            result.inference_ms,
        )
        return to_response(request, result, self.detector.model_version), grpc.StatusCode.OK, ""

    def Detect(  # noqa: N802 - name fixed by the .proto
        self, request: detector_pb2.FrameRequest, context: grpc.ServicerContext
    ) -> detector_pb2.DetectionResponse:
        """Unary RPC: detect objects in one frame."""
        response, code, message = self._detect(request)
        if response is None:
            context.abort(code, message)
        return response

    def DetectStream(  # noqa: N802 - name fixed by the .proto
        self,
        request_iterator: Iterator[detector_pb2.FrameRequest],
        context: grpc.ServicerContext,
    ) -> Iterator[detector_pb2.DetectionResponse]:
        """Bidirectional streaming RPC: one response per frame.

        An invalid frame ends the stream with its status code; the client can
        open a new stream and continue with the next frame.
        """
        for request in request_iterator:
            response, code, message = self._detect(request)
            if response is None:
                context.abort(code, f"frame {request.frame_id}: {message}")
            yield response

    def GetModelInfo(  # noqa: N802 - name fixed by the .proto
        self, request: detector_pb2.ModelInfoRequest, context: grpc.ServicerContext
    ) -> detector_pb2.ModelInfo:
        """Return metadata of the loaded model."""
        return detector_pb2.ModelInfo(
            model_version=self.detector.model_version,
            class_names=list(self.detector.class_names),
            input_size=self.detector.imgsz,
            default_conf_threshold=self.detector.conf,
            device=str(self.detector.device),
        )


def create_server(
    detector: Detector,
    address: str = f"[::]:{PORT}",
    max_workers: int = MAX_WORKERS,
) -> tuple[grpc.Server, int]:
    """Build (but do not start) the gRPC server.

    Args:
        detector: Loaded detector.
        address: Listen address, e.g. ``"[::]:50051"`` or ``"localhost:0"``
            for a random free port.
        max_workers: Size of the request thread pool.

    Returns:
        ``(server, bound_port)``.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ],
    )
    detector_pb2_grpc.add_ObjectDetectorServicer_to_server(ObjectDetectorServicer(detector), server)
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    for name in ("", SERVICE_NAME):
        health_servicer.set(name, health_pb2.HealthCheckResponse.SERVING)
    port = server.add_insecure_port(address)
    return server, port


def serve() -> None:
    """Load the model, start the server and block until SIGINT/SIGTERM."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    detector = YoloDetector()
    logger.info(
        "loaded %s classes=%s imgsz=%d device=%s",
        detector.model_version,
        detector.class_names,
        detector.imgsz,
        detector.device,
    )
    server, port = create_server(detector)
    server.start()
    logger.info("ObjectDetector gRPC server listening on port %d", port)

    def _stop(signum: int, _frame: object) -> None:
        logger.info("signal %d received, shutting down", signum)
        server.stop(grace=5)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
