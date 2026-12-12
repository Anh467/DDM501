"""gRPC server cho ObjectDetectionInference, lắng nghe cổng 50051.

TODO (Task 4.3):
- Implement servicer `ObjectDetector.Detect` từ file pb2 đã compile.
- Trả status gRPC phù hợp: INVALID_ARGUMENT cho payload rỗng/hỏng,
  INTERNAL cho lỗi model.
"""

from __future__ import annotations

PORT = 50051


def serve(port: int = PORT) -> None:
    """Khởi động gRPC server. Chưa implement."""
    raise NotImplementedError("TODO: implement gRPC server")


if __name__ == "__main__":
    serve()
