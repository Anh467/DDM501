# Lab 3 – Multi-Agent Chatbot with LangGraph & Gradio

**Đề tài 2:** Multi-Agent Intelligent Driving Assistant for Traffic Sign Understanding and Road Safety
**Môn:** DDM501 · **Trọng số:** 5% · **Team:** 3–4 người
**Lab trưởng (xlsx):** Phan Gia Bảo
**Điều kiện tiên quyết:** Lab 1 và Lab 2 hoàn thành (theo đề bài)
**Đề bài gốc:** `labs/9.pdf`

> ⚠️ Đề bài gốc là chatbot chính sách công ty (laptop, phụ cấp đi công tác, remote). Đề tài nhóm là trợ lý lái xe về biển báo và an toàn đường bộ. Đề xuất: thay `company_policies.txt` bằng `data/traffic_rules.txt` (tài liệu luật/biển báo chính thức), giữ router 2 nhánh `rag` / `general`. Cần GV xác nhận.

## Team
| Vai trò | Họ tên | MSSV | Ghi chú |
|---|---|---|---|
| Lab trưởng | Phan Gia Bảo | | Graph & router |
| Thành viên | | | RAG (database) |
| Thành viên | | | Agent nodes & prompt |
| Thành viên | | | UI, test, README |

## Mục tiêu
Xây dựng một chatbot đa agent trên LangGraph:
- **Routing node (LLM):** đọc câu hỏi, trả về JSON có cấu trúc `{"route": "rag" | "general"}`.
- **General agent:** chào hỏi, kiến thức chung, hỏi-đáp lập luận.
- **RAG agent:** truy vấn vector store (Chroma) chứa tài liệu đã chia chunk, trả lời chỉ dựa trên context.
- **Gradio UI:** giao diện chat duy nhất, hiển thị nhãn `[Routed via General Agent]` hoặc `[Routed via RAG Agent]`.

## Sơ đồ luồng
```
User (Gradio) -> Entry -> Routing node (LLM, structured output)
                              ├── "rag"     -> RAG agent     ─┐
                              └── "general" -> General agent ─┴-> END -> phản hồi + nhãn route
```

## Các task (theo đề bài)
- [ ] **Task 1 – Setup:** tạo cấu trúc project, venv, `pip install -r requirements.txt`.
- [ ] **Task 2 – Knowledge base:** `data/traffic_rules.txt`; `app/database.py` đọc file, RecursiveCharacterTextSplitter (chunk 500, overlap 50), Chroma persistent, expose retriever.
- [ ] **Task 3 – State & router:** TypedDict `GraphState` (query, messages, context, route, response); router LLM dùng structured output.
- [ ] **Task 4 – Agent nodes:** general node, RAG node với prompt "Answer ONLY using the provided retrieved context…".
- [ ] **Task 5 – Graph:** `app/graph.py` StateGraph, entry point, conditional edge, cả hai nhánh tới END, compile với MemorySaver.
- [ ] **Task 6 – UI:** `app/ui.py` gr.Blocks, gr.Chatbot, gr.Textbox, nút; `main.py` chạy Gradio.

## Biến môi trường (`.env`)
Xem `.env.example`. Tối thiểu: `OPENAI_API_KEY`, `MODEL_NAME`, `CHROMA_DIR`, `DATA_PATH`.

## Chạy nhanh
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                              # điền API key
python main.py                                    # mở Gradio ở http://localhost:7860
pytest -q
```

## Cấu trúc thư mục (theo đề bài)
```
de-tai-2/lab3/
├── data/traffic_rules.txt
├── app/{__init__.py, config.py, database.py, graph.py, ui.py}
├── main.py
├── tests/{__init__.py, test_routing.py}
├── requirements.txt
├── .env.example
└── README.md
```

## Test tối thiểu (rubric yêu cầu ≥ 6)
- Câu chào hỏi -> `general`
- Câu hỏi về luật/biển báo -> `rag`
- Câu toán / lập trình -> `general`
- Câu hỏi ngoài tài liệu -> RAG trả lời "không có thông tin"
- Input rỗng -> xử lý lỗi, không crash
- Graph không lặp vô hạn (kiểm tra số bước)

## Log mẫu (điền sau khi chạy)
Ghi 3–5 lượt hội thoại với trạng thái `route`, số chunk truy xuất và thời gian phản hồi.

## Rubric
| Tiêu chí | Điểm | Ghi chú |
|---|---|---|
| System architecture & LangGraph | 30% | StateGraph khởi tạo đúng (10%), nodes/edges và checkpoint (10%), xử lý lịch sử chat trong State (10%) |
| Intent router accuracy | 20% | Phân loại đúng câu hỏi tài liệu (10%), không lặp vô hạn, không chuyển node sai (10%) |
| RAG performance & integration | 20% | Chunk, index, cấu hình vector store (10%), prompt chống hallucination (10%) |
| Gradio UI | 15% | Chat nhiều lượt (5%), nhãn route mỗi lượt (5%), báo lỗi trên UI (5%) |
| Testing & documentation | 15% | ≥6 test pytest (5%), README đủ lệnh và env (5%), PEP 8 + docstring (5%) |

## Deliverables
1. Source code chạy được với LangGraph
2. `data/traffic_rules.txt`
3. Router LLM có structured output
4. Unit tests pytest
5. `main.py` mở Gradio
6. README đủ kiến trúc, setup và log mẫu

Nộp: một file `.zip` (không kèm `.env`, `venv/`) **và** link GitHub hợp lệ. Deadline: **1 tuần sau buổi lab**.
