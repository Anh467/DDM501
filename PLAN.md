# Kế hoạch đồ án DDM501 – 2 đề tài, 4 lab

> **Đây là kế hoạch ban đầu (12/12/2026), giữ lại để tham khảo.** Đề tài 2 đã đổi thành DevMate, nên
> các phần về trợ lý lái xe và hai thư mục `lab3/`, `lab4/` bên dưới không còn đúng. Hiện trạng xem
> [README.md](README.md) và [de-tai-2/README.md](de-tai-2/README.md).

Nguồn: 4 file đề bài `labs/7.pdf`, `8.pdf`, `9.pdf`, `10.pdf` và bảng `PlanAsssignee.xlsx`.

## 1. Cấu trúc thư mục

```
lmops/
├── PLAN.md                         ← file này
├── de-tai-1/                       ← Traffic Sign Detection and Recognition
│   ├── lab1/                       ← 7.pdf  – YOLO26 + gRPC microservices (5%)
│   └── lab2/                       ← 8.pdf  – Tăng tốc inference & batching (15%)
└── de-tai-2/                       ← Multi-Agent Intelligent Driving Assistant
    ├── lab3/                       ← 9.pdf  – Multi-agent chatbot LangGraph + Gradio (5%)
    └── lab4/                       ← 10.pdf – Observability Langfuse (15%)
```

Mỗi folder lab đã có sẵn README (đề bài tóm tắt, checklist task, rubric) và khung file đúng tên mà đề bài yêu cầu. Chỉ cần implement vào đó.

## 2. Phân công

| Đề tài | Lab | Đề bài | Trọng số | Người đứng tên (xlsx) | Phụ thuộc |
|---|---|---|---|---|---|
| 1 | Lab 1 | Custom object detection YOLO26 + gRPC | 5% | Trần Văn Bảo Thắng | – |
| 1 | Lab 2 | Inference acceleration & batching | 15% | Nguyễn Anh Việt | Cần `best.pt` của Lab 1 |
| 2 | Lab 3 | Multi-agent chatbot (LangGraph + Gradio) | 5% | Phan Gia Bảo | – |
| 2 | Lab 4 | LLM observability (Langfuse) | 15% | Nhật Anh | Cần chatbot của Lab 3 chạy được |

Mỗi lab có 3–4 thành viên. Người đứng tên là lab trưởng, chịu trách nhiệm nộp bài. Danh sách thành viên đầy đủ cần điền vào mục "Team" trong README của từng lab.

### Gợi ý chia việc trong team (4 người)

**Lab 1**
- A – Data & training: dataset, `dataset.yaml`, `train_yolo26.py`, mAP, `best.pt`
- B – gRPC: `protos/detector.proto`, `inference_service/` (detector + server)
- C – Ingestion: `stream_ingestion/ingest.py` (decode, resize, JPEG, reconnect)
- D – Docker & test: `Dockerfile`, `docker-compose.yml`, `tests/test_grpc.py`, README

**Lab 2**
- A – Export: `export_accelerated.py` (FP16, TensorRT/OpenVINO/ONNX), so sánh kích thước FP32 vs FP16
- B – Server batch: `protos/detector.proto` (bản batch), `detector_accelerated.py`, `server_accelerated.py`
- C – Ingestion batch: `ingest_batched.py` (nhiều "camera" ảo, buffer, gửi batch)
- D – Benchmark: `tests/test_benchmark.py`, bảng latency vs batch trong README, `Dockerfile.cpu`

**Lab 3**
- A – RAG: `data/`, `app/config.py`, `app/database.py` (Chroma + splitter)
- B – Graph: `app/graph.py` (State, router LLM có structured output, nodes, conditional edge)
- C – Nodes & prompt: general agent, RAG agent với prompt "chỉ dùng context", chống hallucination
- D – UI & test: `app/ui.py`, `main.py`, `tests/test_routing.py` (≥6 test), README + log mẫu

**Lab 4**
- A – Hạ tầng: `docker-compose.yml`, `.env`, `app/config.py`, đăng ký API key trên localhost:3000
- B – Tracing: `app/tracing.py` (CallbackHandler, trace_id, metadata user_id/session_id/tags)
- C – Feedback: `app/feedback.py` + `app/ui.py` (nút 👍/👎 gọi score 1.0 / 0.0)
- D – Test & báo cáo: `tests/test_observability.py` (≥4 test), chụp 3 screenshot, xuất PDF

Nếu team 3 người thì gộp A+D.

## 3. Timeline (tính theo ngày sau buổi lab; điền ngày thật khi biết)

Deadline của mọi lab là **1 tuần sau buổi lab**. Vì Lab 2 cần `best.pt` từ Lab 1 và Lab 4 cần chatbot của Lab 3, nên hai lab sau trong mỗi đề tài nên bắt đầu sau khi lab trước đã chạy được.

| Ngày | Lab 1 | Lab 2 | Lab 3 | Lab 4 |
|---|---|---|---|---|
| 1–2 | Setup env, gán nhãn, dataset.yaml | Đọc Lab 1, copy code, chọn nền tảng (GPU/CPU) | Setup env, viết `company_policies`→`traffic_rules.txt`, `database.py` | Docker Compose Langfuse, tạo API key |
| 3–4 | Train YOLO26-Nano, kiểm tra mAP50, xuất `best.pt` | Export FP16 (engine/xml/onnx), kiểm tra kích thước | State, router LLM, general & RAG node | `.env`, `config.py`, CallbackHandler, trace nested |
| 5–6 | Proto, inference server, ingestion client | Proto batch, server batch, ingest batch | `graph.py`, `ui.py`, `main.py` | Metadata user_id/session_id/tags, feedback 👍/👎 |
| 7 | Docker, compose, test gRPC, README, **nộp** | Benchmark, Dockerfile.cpu, README bảng, **nộp** | Test routing, log mẫu, README, **nộp** | Test, chụp screenshot, PDF, README, **nộp** |

Lưu ý: mỗi đề tài có buổi demo cuối. Video demo nằm trong yêu cầu của bảng phân công (xem mục 5).

## 4. Các điểm cần xác nhận (ưu tiên hỏi GV)

1. **Tên lab của `10.pdf`.** Bạn ghi "lab1" cho đề tài 2 nhưng PDF ghi **LAB 4**, bảng xlsx ghi **lab4**, và đề bài yêu cầu hoàn thành Lab 1–3 trước. Tôi đã đặt folder là `lab4`. Nếu bạn muốn đổi, chỉ cần đổi tên folder.
2. **Dữ liệu của đề tài 1.** Đề bài Lab 1–2 dùng bãi đỗ xe (parking car), còn đề tài là nhận diện **biển báo giao thông**. Đề xuất giữ nguyên kiến trúc và rubric nhưng đổi dataset sang biển báo (GTSRB hoặc tự gán nhãn). Cần GV đồng ý.
3. **Dữ liệu của đề tài 2.** Đề bài Lab 3 là chatbot chính sách công ty, còn đề tài là trợ lý lái xe. Đề xuất thay `company_policies.txt` bằng tài liệu luật giao thông / biển báo, và giữ router 2 nhánh (`rag` / `general`).
4. **Deliverable video demo.** Bảng xlsx ghi "delivery bao gồm video demo + source code", nhưng đề bài PDF không nhắc video. Cần xác nhận.
5. **Ngày deadline cụ thể** và định dạng nộp (zip hay link GitHub private + cấp quyền viewer cho GV).
6. **Phiên bản Langfuse.** Đề bài dùng image `langfuse/langfuse:2` nên Python SDK phải là 2.x (`from langfuse.callback import CallbackHandler`). SDK 3.x đổi API.

## 5. Quy ước chung cho cả team

- **Git:** mỗi lab một repo GitHub private (hoặc một folder con trong repo chung). Làm việc theo nhánh `feature/<tên-task>`, merge qua PR, lab trưởng review.
- **Không commit:** `.env`, `venv/`, dataset gốc, ảnh lớn. `best.pt` và `runs/` cần giữ để nộp, dùng Git LFS hoặc Google Drive và ghi link trong README.
- **Python 3.10+**, PEP 8, có docstring và type hint (rubric yêu cầu).
- **Port:** gRPC inference `50051`, Langfuse web `3000`, Postgres `5432`.
- **Nộp bài:** một file `.zip` chứa source, không kèm `.env` và `venv/`, hoặc link GitHub private + viewer cho GV. Lab 3 và 4 yêu cầu mỗi file nộp phải có link GitHub hợp lệ.
- **Checklist trước khi nộp:** README có lệnh chạy, `pytest` xanh, `docker compose up` chạy được, đã chụp/quay demo, thành viên đều đã đọc lại code.

## 6. Tổng điểm rubric

| Lab | Trọng số | Tiêu chí chính |
|---|---|---|
| Lab 1 | 5% | Model, gRPC server, stream ingestion, Docker & test, README |
| Lab 2 | 15% | Export FP16, server batch, ingest batch, benchmark, README |
| Lab 3 | 5% | StateGraph, router accuracy, RAG chống hallucination, Gradio, test & README |
| Lab 4 | 15% | Docker Compose Langfuse, tracing, metadata, feedback 👍/👎, test & PDF |

Chi tiết từng tiêu chí nằm trong README của từng lab.
