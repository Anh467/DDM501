"""Inference core batch: tự chọn engine nhanh nhất có sẵn (Task 3.2).

Thứ tự ưu tiên: TensorRT `.engine` > OpenVINO `best_openvino_model/` > ONNX `.onnx` > PyTorch `.pt`.

TODO:
- Dò file có trong models/ theo thứ tự ưu tiên ở trên.
- predict_batch(list[bytes]) -> list[list[Box]]; xử lý ảnh bytes hỏng ở từng phần tử.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PRIORITY: tuple[str, ...] = ("best.engine", "best_openvino_model", "best.onnx", "best.pt")


@dataclass
class Box:
    """Một detection đã chuẩn hoá."""

    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def pick_weights(model_dir: str = "models") -> Path:
    """Trả về file/thư mục model có ưu tiên cao nhất đang tồn tại."""
    for name in PRIORITY:
        candidate = Path(model_dir) / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Không có model nào trong {model_dir}")


class AcceleratedDetector:
    """Detector batch hỗ trợ nhiều runtime."""

    def __init__(self, model_dir: str = "models") -> None:
        """Chọn và nạp model. Chưa implement."""
        self.weights = pick_weights(model_dir)

    def predict_batch(self, images: list[bytes]) -> list[list[Box]]:
        """Chạy inference cho cả batch. Chưa implement."""
        raise NotImplementedError("TODO: batch inference")
