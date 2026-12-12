# Lab 1 – Custom Computer Vision Object Detection with YOLO26

**Đề tài 1:** Traffic Sign Detection and Recognition
**Môn:** DDM501 · **Trọng số:** 5% · **Team:** 3–4 người
**Lab trưởng (xlsx):** Trần Văn Bảo Thắng
**Đề bài gốc:** `labs/7.pdf`

> ⚠️ Đề bài gốc dùng bãi đỗ xe (parking car). Đề tài của nhóm là biển báo giao thông. Cần GV xác nhận trước khi đổi dataset.

## Team
| Vai trò | Họ tên | MSSV | Ghi chú |
|---|---|---|---|
| Lab trưởng | Trần Văn Bảo Thắng | | Data & training / tổng hợp |
| Thành viên | | | Inference service (gRPC) |
| Thành viên | | | Stream ingestion |
| Thành viên | | | Docker & test |

## Mục tiêu
Xây hệ thống phát hiện đối tượng theo kiến trúc microservices:
1. **StreamIngestion**: đọc frame từ camera (RTSP hoặc video), decode, resize, nén JPEG, gửi qua gRPC.
2. **ObjectDetectionInference**: gRPC server nạp model YOLO26-Nano đã fine-tune, trả class, confidence và bounding box.

## Các task (theo đề bài)
- [ ] **Task 1 – Setup:** tạo cấu trúc project, venv Python 3.10+, cài `grpcio`, `grpcio-tools`, `ultralytics`, OpenCV.
- [ ] **Task 2 – Dataset:** chia `data/train` và `data/val` (images + labels theo định dạng YOLO), viết `data/dataset.yaml`.
- [ ] **Task 3 – Fine-tune:** chạy `train_yolo26.py`, kiểm tra mAP50, lưu `best.pt` vào `models/`.
- [ ] **Task 4 – gRPC:** viết `protos/detector.proto`, compile ra Python, viết `inference_service/` và `stream_ingestion/`.
- [ ] **Task 5 – Container & test:** `Dockerfile` multi-target, `docker-compose.yml` (mạng bridge backend), `tests/test_grpc.py`.

## Định dạng nhãn YOLO
Mỗi object là một dòng trong file `.txt`: `class_id x_center y_center width height`, với 4 giá trị toạ độ đã chuẩn hoá về [0, 1] theo kích thước ảnh.

## Cấu trúc thư mục (theo đề bài)
```
de-tai-1/lab1/
├── protos/detector.proto
├── stream_ingestion/{__init__.py, ingest.py}
├── inference_service/{__init__.py, server.py, detector.py}
├── data/{dataset.yaml, train/{images,labels}, val/{images,labels}}
├── models/                  # best.pt
├── tests/{__init__.py, test_grpc.py}
├── train_yolo26.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Chạy nhanh (sau khi implement)
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m grpc_tools.protoc -I protos --python_out=. --grpc_python_out=. protos/detector.proto
python train_yolo26.py
python -m inference_service.server                # gRPC :50051
python -m stream_ingestion.ingest --source <rtsp-or-video>
pytest -q
docker compose up --build
```

## Rubric
| Tiêu chí | Điểm | Ghi chú |
|---|---|---|
| Working ML model | 25% | Load bằng Ultralytics (10%), detect đúng class (10%), log mAP curves (5%) |
| gRPC inference server | 25% | Đúng `.proto` (5%), xử lý binary (10%), lỗi input/bytes hỏng (5%), status code gRPC (5%) |
| Stream ingestion | 20% | Decode & downscale (8%), nén JPEG độ trễ thấp (7%), reconnect (5%) |
| Docker & gRPC orchestration | 15% | Build base & target (5%), compose chạy sạch (5%), test qua mock channel (5%) |
| Documentation & quality | 15% | README đủ + sơ đồ (5%), hướng dẫn gRPC (5%), PEP 8 + docstring + typing (5%) |

Test cần cover: payload rỗng, kết nối lỗi, bytes hỏng.

## Deliverables
1. `best.pt` + `runs/train/` (log train và đánh giá)
2. `protos/detector.proto` + file Python đã compile
3. Module stream ingestion
4. Inference microservice
5. `Dockerfile` và `docker-compose.yml`
6. Test suite pass
7. Video demo (xác nhận yêu cầu với GV)

Deadline: **1 tuần sau buổi lab**.
