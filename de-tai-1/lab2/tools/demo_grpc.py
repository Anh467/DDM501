"""Live demo of the gRPC contract: happy path and error handling.

Sends a real photo, then an empty payload, corrupted bytes and a tiny image,
and prints the gRPC status code of each call. With ``--batch`` (Lab 2 server)
it also sends a ``DetectBatch`` with one bad frame and an empty batch.

Usage::

    python -m tools.demo_grpc                       # server on localhost:50051
    python -m tools.demo_grpc --batch               # Lab 2: DetectBatch too
    python -m tools.demo_grpc --target host:50051
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import grpc
import numpy as np

from protos import detector_pb2, detector_pb2_grpc

SAMPLE = Path(__file__).resolve().parent.parent / "tests" / "assets" / "sample_signs.jpg"
GREEN, RED, DIM, BOLD, END = "\033[32m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"


def show(title: str, call) -> None:  # noqa: ANN001 - any zero-argument callable
    """Run ``call`` and print OK + summary or the gRPC error code."""
    started = time.perf_counter()
    try:
        summary = call()
        ms = (time.perf_counter() - started) * 1000
        print(f"{GREEN}✔ OK{END}  {BOLD}{title}{END}  {DIM}({ms:.0f} ms){END}\n     {summary}")
    except grpc.RpcError as exc:
        print(f"{RED}✘ {exc.code().name}{END}  {BOLD}{title}{END}\n     {DIM}{exc.details()}{END}")


def boxes(detections) -> str:  # noqa: ANN001 - repeated protobuf field
    """One-line summary of detections."""
    if not detections:
        return "no signs"
    return ", ".join(f"{d.class_name} {d.confidence:.2f}" for d in detections)


def main() -> None:
    """Run the demo calls."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", default="localhost:50051")
    parser.add_argument("--batch", action="store_true", help="also demo DetectBatch (Lab 2)")
    args = parser.parse_args()

    image = SAMPLE.read_bytes()
    tiny = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    channel = grpc.insecure_channel(args.target)
    stub = detector_pb2_grpc.ObjectDetectorStub(channel)

    print(f"\n{BOLD}gRPC server {args.target}{END}\n")
    show(
        "GetModelInfo",
        lambda: (
            lambda i: f"{i.model_version} · classes {list(i.class_names)} · input {i.input_size} px"
        )(stub.GetModelInfo(detector_pb2.ModelInfoRequest(), timeout=10)),
    )
    show(
        f"Detect · real photo ({len(image) // 1024} KB)",
        lambda: boxes(
            stub.Detect(detector_pb2.FrameRequest(image=image, camera_id="demo"), timeout=30)
            .detections
        ),
    )
    show(
        "Detect · empty payload",
        lambda: stub.Detect(detector_pb2.FrameRequest(image=b""), timeout=10),
    )
    show(
        "Detect · corrupted bytes",
        lambda: stub.Detect(detector_pb2.FrameRequest(image=b"\x00not-a-jpeg" * 50), timeout=10),
    )
    show(
        "Detect · image too small (8x8)",
        lambda: stub.Detect(detector_pb2.FrameRequest(image=tiny), timeout=10),
    )

    if args.batch:
        frames = [image, b"\x00broken", image, image]

        def batch() -> str:
            response = stub.DetectBatch(
                detector_pb2.BatchRequest(
                    batch_id="demo",
                    frames=[
                        detector_pb2.FrameRequest(image=f, camera_id=f"cam{i + 1}")
                        for i, f in enumerate(frames)
                    ],
                ),
                timeout=30,
            )
            lines = [
                f"{r.camera_id}: "
                + (
                    boxes(r.detections)
                    if r.status == detector_pb2.FRAME_OK
                    else f"{RED}FRAME_INVALID{END} {DIM}{r.error}{END}"
                )
                for r in response.results
            ]
            head = f"model {response.inference_ms:.0f} ms for {response.batch_size} frames"
            return head + "\n     " + "\n     ".join(lines)

        show("DetectBatch · 4 frames, one corrupted", batch)
        show(
            "DetectBatch · empty batch",
            lambda: stub.DetectBatch(detector_pb2.BatchRequest(), timeout=10),
        )
    channel.close()
    print()


if __name__ == "__main__":
    main()
