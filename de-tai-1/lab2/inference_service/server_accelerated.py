"""Batched gRPC inference server (Tasks 3.1 and 4.4), port 50051.

Adds ``DetectBatch`` to the Lab 1 service and loads the fastest compiled model
available (see ``detector_accelerated.select_model``).

Validation of a ``BatchRequest``:

==============================================  ===============================
Situation                                       Result
==============================================  ===============================
no frames                                       ``INVALID_ARGUMENT``
more than ``MAX_BATCH_SIZE`` frames             ``INVALID_ARGUMENT``
``conf_threshold`` outside [0, 1)               ``INVALID_ARGUMENT``
request larger than the message limit           ``RESOURCE_EXHAUSTED`` (gRPC)
one frame empty / corrupted / wrong size        ``OK``; that ``FrameResult`` has
                                                ``status=FRAME_INVALID`` and an
                                                error, other frames are served
every frame invalid                             ``OK``; all results invalid,
                                                ``batch_size=0``
model failure                                   ``INTERNAL``
==============================================  ===============================

Run::

    python -m inference_service.server_accelerated
    MODEL_SELECT=benchmark python -m inference_service.server_accelerated
    MODEL_PATH=models/best_fp32.onnx python -m inference_service.server_accelerated
"""

from __future__ import annotations

import logging
import os
import signal
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from inference_service.detector_accelerated import (
    AcceleratedDetector,
    BatchTooLargeError,
    EmptyBatchError,
    load_best_detector,
)
from inference_service.server import ObjectDetectorServicer
from protos import detector_pb2, detector_pb2_grpc

logger = logging.getLogger("inference_service.accelerated")

PORT = int(os.getenv("GRPC_PORT", "50051"))
MAX_WORKERS = int(os.getenv("GRPC_MAX_WORKERS", "8"))
#: A batch of 16 JPEG frames at 960 px is about 1.5 MB; leave headroom.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
SERVICE_NAME = detector_pb2.DESCRIPTOR.services_by_name["ObjectDetector"].full_name


def _detections(boxes: list) -> list[detector_pb2.Detection]:
    """Convert ``Box`` objects to protobuf detections."""
    return [
        detector_pb2.Detection(
            class_id=b.class_id,
            class_name=b.class_name,
            confidence=b.confidence,
            box=detector_pb2.BoundingBox(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2),
        )
        for b in boxes
    ]


class BatchedObjectDetectorServicer(ObjectDetectorServicer):
    """Lab 1 servicer plus ``DetectBatch`` and a richer ``GetModelInfo``."""

    detector: AcceleratedDetector

    def DetectBatch(  # noqa: N802 - name fixed by the .proto
        self, request: detector_pb2.BatchRequest, context: grpc.ServicerContext
    ) -> detector_pb2.BatchResponse:
        """Run every frame of the request through the model as one batch."""
        if not 0.0 <= request.conf_threshold < 1.0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "conf_threshold must be in [0, 1)")
        try:
            result = self.detector.predict_batch(
                [frame.image for frame in request.frames], conf=request.conf_threshold or None
            )
        except (EmptyBatchError, BatchTooLargeError) as exc:
            logger.warning("batch %s rejected: %s", request.batch_id, exc)
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception:  # noqa: BLE001 - never leak internals to the client
            logger.exception("batch %s failed", request.batch_id)
            context.abort(grpc.StatusCode.INTERNAL, "batch inference failed")

        results = []
        for frame, outcome in zip(request.frames, result.outcomes, strict=True):
            results.append(
                detector_pb2.FrameResult(
                    camera_id=frame.camera_id,
                    frame_id=frame.frame_id,
                    timestamp_ms=frame.timestamp_ms,
                    status=detector_pb2.FRAME_OK if outcome.ok else detector_pb2.FRAME_INVALID,
                    error=outcome.error,
                    detections=_detections(outcome.boxes),
                    image_width=outcome.width,
                    image_height=outcome.height,
                )
            )
        invalid = len(request.frames) - result.batch_size
        logger.debug(
            "batch %s: %d frames (%d invalid) model %.1f ms",
            request.batch_id,
            len(request.frames),
            invalid,
            result.inference_ms,
        )
        return detector_pb2.BatchResponse(
            batch_id=request.batch_id,
            results=results,
            batch_size=result.batch_size,
            inference_ms=result.inference_ms,
            preprocess_ms=result.preprocess_ms,
            model_version=self.detector.model_version,
        )

    def GetModelInfo(  # noqa: N802 - name fixed by the .proto
        self, request: detector_pb2.ModelInfoRequest, context: grpc.ServicerContext
    ) -> detector_pb2.ModelInfo:
        """Return metadata including runtime, precision and batch limit."""
        det = self.detector
        return detector_pb2.ModelInfo(
            model_version=det.model_version,
            class_names=list(det.class_names),
            input_size=det.imgsz,
            default_conf_threshold=det.conf,
            device=str(det.device),
            runtime=getattr(det, "runtime", "unknown"),
            precision=getattr(det, "precision", "unknown"),
            max_batch_size=getattr(det, "max_batch_size", 1),
            weights_path=str(getattr(getattr(det, "candidate", None), "path", "")),
        )


def create_server(
    detector: AcceleratedDetector,
    address: str = f"[::]:{PORT}",
    max_workers: int = MAX_WORKERS,
) -> tuple[grpc.Server, int]:
    """Build (but do not start) the batched server.

    Args:
        detector: Loaded batched detector (or a test double).
        address: Listen address; ``"localhost:0"`` picks a free port.
        max_workers: Request thread pool size.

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
    detector_pb2_grpc.add_ObjectDetectorServicer_to_server(
        BatchedObjectDetectorServicer(detector), server
    )
    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    for name in ("", SERVICE_NAME):
        health_servicer.set(name, health_pb2.HealthCheckResponse.SERVING)
    port = server.add_insecure_port(address)
    return server, port


def serve() -> None:
    """Select and load the fastest model, then serve until SIGINT/SIGTERM."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    detector = load_best_detector()
    logger.info(
        "serving %s runtime=%s precision=%s classes=%s max_batch=%d",
        detector.model_version,
        detector.runtime,
        detector.precision,
        detector.class_names,
        detector.max_batch_size,
    )
    server, port = create_server(detector)
    server.start()
    logger.info("batched ObjectDetector gRPC server listening on port %d", port)

    def _stop(signum: int, _frame: object) -> None:
        logger.info("signal %d received, shutting down", signum)
        server.stop(grace=5)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
