"""Compile `models/best.pt` sang TensorRT / OpenVINO / ONNX, có tuỳ chọn FP16 (Task 2).

Ví dụ:
    python export_accelerated.py --format onnx --half
    python export_accelerated.py --format engine --half     # cần GPU NVIDIA
    python export_accelerated.py --format openvino --half

TODO:
- Gọi YOLO("models/best.pt").export(format=..., half=...).
- In kích thước file FP32 vs FP16 để đưa vào README (rubric 5%).
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Export YOLO26 sang runtime tối ưu.")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--format", choices=["engine", "openvino", "onnx"], required=True)
    parser.add_argument("--half", action="store_true", help="xuất FP16")
    return parser.parse_args()


def main() -> None:
    """Chạy export. Chưa implement."""
    args = parse_args()
    raise NotImplementedError(f"TODO: export {args.weights} -> {args.format} (half={args.half})")


if __name__ == "__main__":
    main()
