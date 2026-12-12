"""gRPC server batch, cổng 50051 (Task 3.1 và 4.4).

TODO:
- Implement DetectBatch(BatchRequest) -> BatchResponse.
- Batch rỗng -> trả BatchResponse rỗng (không crash), hoặc INVALID_ARGUMENT nếu quy định trong README.
- Frame lỗi -> ghi vào FrameResult.error, các frame còn lại vẫn xử lý.
- Giữ Detect cho frame đơn để tương thích Lab 1.
"""

from __future__ import annotations

PORT = 50051


def serve(port: int = PORT) -> None:
    """Khởi động server batch. Chưa implement."""
    raise NotImplementedError("TODO: batched gRPC server")


if __name__ == "__main__":
    serve()
