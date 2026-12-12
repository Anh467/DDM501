"""Fine-tune YOLO26-Nano trên dataset tự chuẩn bị (Task 3).

Chạy: python train_yolo26.py
Kết quả: runs/train/.../weights/best.pt -> copy sang models/best.pt.
"""

from __future__ import annotations

from ultralytics import YOLO

BASE_WEIGHTS = "yolo26n.pt"  # kiểm tra tên weights chính xác trên Ultralytics
DATA_YAML = "data/dataset.yaml"
EPOCHS = 50
IMG_SIZE = 640


def main() -> None:
    """Train model và in đường dẫn best.pt. Chưa đồng bộ hyperparameter."""
    model = YOLO(BASE_WEIGHTS)
    model.train(data=DATA_YAML, epochs=EPOCHS, imgsz=IMG_SIZE, project="runs", name="train")
    # TODO: copy best.pt sang models/ và ghi mAP50 vào README (Task 3.2–3.3)


if __name__ == "__main__":
    main()
