"""StreamIngestion client: đọc frame từ RTSP/video, resize, nén JPEG, gửi gRPC.

TODO (Task 4.4):
- Mở nguồn bằng cv2.VideoCapture (RTSP hoặc file).
- Downscale frame, nén JPEG để giảm kích thước payload.
- Gọi ObjectDetector.Detect qua gRPC tới inference service.
- Reconnect khi mất stream (backoff, tối đa N lần).
"""

from __future__ import annotations


def run_ingestion(source: str, target: str = "localhost:50051") -> None:
    """Đọc frame từ `source` và gửi tới inference server tại `target`.

    Args:
        source: đường dẫn RTSP hoặc file video.
        target: địa chỉ gRPC của inference service.
    """
    raise NotImplementedError("TODO: implement ingestion loop")


if __name__ == "__main__":
    raise SystemExit("Dùng: python -m stream_ingestion.ingest --source <rtsp-or-video>")
