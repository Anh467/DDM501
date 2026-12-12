# Lab 2 – Production Inference Acceleration & Batch Processing (YOLO26)

**Đề tài 1:** Traffic Sign Detection and Recognition
**Môn:** DDM501 · **Trọng số:** 15% · **Team:** 3–4 người
**Lab trưởng (xlsx):** Nguyễn Anh Việt
**Điều kiện tiên quyết:** Lab 1 hoàn thành (cần `models/best.pt`)
**Đề bài gốc:** `labs/8.pdf`

## Team
| Vai trò | Họ tên | MSSV | Ghi chú |
|---|---|---|---|
| Lab trưởng | Nguyễn Anh Việt | | Export & tổng hợp |
| Thành viên | | | Server batch |
| Thành viên | | | Ingest batch |
| Thành viên | | | Benchmark & Docker |

## Bắt đầu từ đâu
1. Copy toàn bộ code của `de-tai-1/lab1/` sang thư mục này (hoặc tạo nhánh từ repo Lab 1).
2. Đặt `best.pt` vào `models/`.
3. Các file trong folder này là **phần thêm/sửa** của Lab 2. Các file có sẵn ở Lab 1 giữ nguyên, trừ `protos/detector.proto` được thay bằng bản batch.

## Mục tiêu
Đưa model từ PyTorch sang runtime tối ưu, rồi gom nhiều frame từ 8 camera ảo thành batch để tăng throughput. Cuối cùng đo latency và throughput theo batch size và độ chính xác (FP32 vs FP16).

| Nền tảng | Định dạng compile | Ghi chú |
|---|---|---|
| NVIDIA GPU (Jetson/RTX) | TensorRT `.engine` | `pip install tensorrt`, cần CUDA |
| Intel CPU/GPU | OpenVINO `.xml/.bin` | `pip install openvino` |
| Cross-platform | ONNX `.onnx` (CUDA/CPU EP) | `pip install onnxruntime` |

Nhóm chọn ít nhất một nền tảng và ghi rõ phần cứng vào README.

## Các task (theo đề bài)
- [ ] **Task 1 – Env:** xác định GPU hoặc CPU, cài bindings tương ứng, sửa `protos/detector.proto` thành batch.
- [ ] **Task 2 – Export:** viết `export_accelerated.py`, export FP16, in kích thước file FP32 vs FP16.
- [ ] **Task 3 – Server batch:** `inference_service/server_accelerated.py` nhận list ảnh; `detector_accelerated.py` tự chọn engine tốt nhất có sẵn (`.engine` > `.onnx` > `.pt`).
- [ ] **Task 4 – Ingest batch:** `stream_ingestion/ingest_batched.py` mô phỏng nhiều camera ảo, queue frame, gửi một gRPC batch.
- [ ] **Task 5 – Docker & benchmark:** `Dockerfile.cpu` (OpenVINO + ONNX Runtime), `tests/test_benchmark.py`, bảng latency vs batch trong README.

## Bảng benchmark (điền sau khi đo)
| Precision | Batch size | Latency p50 (ms) | Latency p95 (ms) | Throughput (FPS) |
|---|---|---|---|---|
| FP32 | 1 | | | |
| FP32 | 4 | | | |
| FP32 | 8 | | | |
| FP16 | 1 | | | |
| FP16 | 4 | | | |
| FP16 | 8 | | | |

Kèm kích thước file: FP32 `…MB`, FP16 `…MB`.

## Cấu trúc (phần thêm mới)
```
de-tai-1/lab2/
├── export_accelerated.py
├── protos/detector.proto          # bản batch (thay bản Lab 1)
├── inference_service/
│   ├── detector_accelerated.py
│   └── server_accelerated.py
├── stream_ingestion/ingest_batched.py
├── tests/test_benchmark.py
├── Dockerfile.cpu
├── requirements.txt
└── README.md
```

## Rubric
| Tiêu chí | Điểm | Ghi chú |
|---|---|---|
| Model optimization & export | 25% | Đúng `export_accelerated.py` (10%), tạo binary FP16 (10%), so sánh kích thước FP16 vs FP32 (5%) |
| Batched inference server | 25% | Parse multi-frame (10%), tự load engine nhanh nhất (10%), validate batch và xử lý lỗi (5%) |
| Multi-stream ingestion | 20% | Mô phỏng nhiều kênh video (10%), buffer hiệu quả trước khi gửi (10%) |
| Stress benchmark & testing | 20% | Test benchmark pytest (10%), assertion latency (5%), bảng/biểu đồ FPS vs batch (5%) |
| Documentation & quality | 10% | Yêu cầu phần cứng, lệnh Docker, hướng dẫn deploy |

## Deliverables
1. `export_accelerated.py` + file model (`best.engine` / `best.onnx` / `best_openvino_model/`) + log export
2. `protos/` đã compile
3. `inference_service/` và `stream_ingestion/` (bản batch)
4. Bảng benchmark trong README + `tests/test_benchmark.py` pass
5. Video demo (xác nhận với GV)

Deadline: **1 tuần sau buổi lab**.
