# Lab 4 – LLM Observability, Monitoring & Evaluation (Langfuse)

**Đề tài 2:** Multi-Agent Intelligent Driving Assistant for Traffic Sign Understanding and Road Safety
**Môn:** DDM501 · **Trọng số:** 15% · **Team:** 3–4 người
**Lab trưởng (xlsx):** Nhật Anh
**Điều kiện tiên quyết:** Lab 1, 2, 3 hoàn thành (cần chatbot của Lab 3)
**Đề bài gốc:** `labs/10.pdf`

> ⚠️ Folder đặt tên `lab4` theo tiêu đề trong PDF ("LAB 4") và bảng xlsx ("lab4"). Đề bài trước đó ghi "lab1" cho file này; nếu GV muốn đúng tên đó thì đổi tên folder.

> ⚠️ Dùng Langfuse **SDK 2.x** để khớp với image `langfuse/langfuse:2`. Import đúng: `from langfuse.callback import CallbackHandler`. SDK 3.x đổi API.

## Team
| Vai trò | Họ tên | MSSV | Ghi chú |
|---|---|---|---|
| Lab trưởng | Nhật Anh | | Hạ tầng & tổng hợp |
| Thành viên | | | Tracing LangGraph |
| Thành viên | | | Feedback Gradio |
| Thành viên | | | Test, screenshot, PDF |

## Mục tiêu
Mở rộng chatbot Lab 3 để:
1. Chạy **Langfuse self-hosted** bằng Docker Compose (dữ liệu không ra khỏi mạng nội bộ).
2. Gắn **CallbackHandler** để mỗi lượt hỏi thành một trace, mỗi node thành span, mỗi lần gọi LLM thành generation.
3. Gắn metadata: `user_id`, `session_id`, `tags` (ví dụ `["v1-router-gpt-4omini"]`) để phân tích chi phí và route.
4. Thêm nút 👍 / 👎 gọi `score` 1.0 / 0.0 lên đúng `trace_id`.

## Cấu trúc
```
de-tai-2/lab4/
├── docker-compose.yml         # Langfuse web + PostgreSQL (volume pgdata)
├── .env.example
├── app/
│   ├── config.py              # đọc .env (LANGFUSE_HOST, keys)
│   ├── tracing.py             # tạo CallbackHandler với trace_id, metadata
│   ├── feedback.py            # gửi score theo trace_id, xử lý trace_id rỗng
│   ├── graph.py               # copy từ Lab 3, thêm callback/config
│   └── ui.py                  # Gradio: gr.State lưu trace_id, nút 👍/👎
├── tests/
│   ├── __init__.py
│   └── test_observability.py  # ≥ 4 test
├── reports/                   # PDF export (screenshot)
├── requirements.txt
└── README.md
```

Bắt đầu: copy toàn bộ `de-tai-2/lab3/` vào đây, rồi thêm các file trên.

## Các task (theo đề bài)
- [ ] **Task 1 – Docker:** `docker compose up -d`, mở http://localhost:3000, đăng ký admin, tạo API key, điền `.env`.
- [ ] **Task 2 – Tracing:** `CallbackHandler` trỏ về `LANGFUSE_HOST`, truyền qua `config={"callbacks": [...]}`; kiểm tra node thành span và LLM thành generation.
- [ ] **Task 3 – Metadata:** `user_id`, `session_id` (UUID theo tab Gradio), `tags`.
- [ ] **Task 4 – Feedback:** lưu `trace_id` trong `gr.State`, nút 👍 -> score 1.0, 👎 -> score 0.0.

## Chạy nhanh
```bash
docker compose up -d                 # Langfuse tại http://localhost:3000
cp .env.example .env                 # điền OPENAI_API_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
pip install -r requirements.txt
python main.py                       # Gradio tại http://localhost:7860
pytest -q
docker compose down                  # dừng; thêm -v nếu muốn xoá dữ liệu
```

## Biến môi trường
Xem `.env.example`. Không commit `.env`. Thông tin đăng nhập local chỉ dùng cho máy nhóm.

## Test (rubric: ≥ 4)
- Trace sinh ra có `trace_id` đúng định dạng UUID.
- Feedback với `trace_id` rỗng hoặc thiếu được xử lý nhẹ nhàng (không crash, báo lỗi rõ).
- Cấu hình host và giới hạn kết nối được kiểm tra (`LANGFUSE_HOST` là localhost:3000, có timeout).
- Route classification (tái sử dụng test Lab 3).

## Deliverables
1. `docker-compose.yml` chạy được Langfuse + PostgreSQL
2. Code đã instrument (CallbackHandler, metadata, feedback)
3. `tests/test_observability.py` pass
4. **PDF export** gồm 3 ảnh chụp:
   - (a) dashboard Langfuse tại localhost:3000
   - (b) một trace đầy đủ, thấy đường đi Router -> Specialist node
   - (c) bảng Scores có giá trị 1.0 và 0.0
5. README: lệnh khởi động Docker, cấu hình credential local

Nộp: một file `.zip` (không kèm `.env`, `venv/`) **và** link GitHub hợp lệ. Deadline: **1 tuần sau buổi lab**.

## Rubric
| Tiêu chí | Điểm | Ghi chú |
|---|---|---|
| Self-hosted infrastructure | 25% | Compose có volume PG (10%), đăng ký workspace và API key trên port 3000 (15%) |
| Langfuse integration & graph tracing | 20% | CallbackHandler đúng host (5%), trace gửi khi có query (5%), node thành span lồng nhau (10%) |
| Cost tracking & analytical metadata | 20% | Tính token và chi phí USD (5%), tag session_id, user_id, route_taken (15%) |
| Online feedback (evaluation) | 25% | Trace ID đúng trên UI (10%), nút 👍/👎 ghi score vào đúng trace (15%) |
| Testing & documentation | 10% | Hướng dẫn Docker trong README (5%), test pass (5%) |
