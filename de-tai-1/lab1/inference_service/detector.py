"""Wrapper YOLO26: nạp `models/best.pt` và chạy inference trên ảnh bytes.

TODO (Task 4.3):
- Load model bằng Ultralytics API (YOLO("models/best.pt")).
- Decode bytes -> ảnh (cv2.imdecode), kiểm tra kích thước / bytes hỏng.
- Trả về list (class_name, confidence, x1, y1, x2, y2).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Box:
    """Một detection đã chuẩn hoá để trả về gRPC."""

    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class YoloDetector:
    """Bao bọc model YOLO26 để dùng trong gRPC server."""

    def __init__(self, weights: str = "models/best.pt") -> None:
        """Nạp trọng số. Chưa implement."""
        self.weights = weights

    def predict(self, image_bytes: bytes) -> list[Box]:
        """Chạy inference trên bytes ảnh. Chưa implement."""
        raise NotImplementedError("TODO: implement YOLO26 inference")
