# DDM501 AI DevOps – team project

Two topics, four labs.

| Topic | Labs | Folder | What it is |
|---|---|---|---|
| 1. Traffic Sign Detection and Recognition | Lab 1, Lab 2 | [`de-tai-1/lab1`](de-tai-1/lab1/README.md), [`de-tai-1/lab2`](de-tai-1/lab2/README.md) | A fine-tuned YOLO26n detector behind gRPC, then compiled to OpenVINO / ONNX and batched for eight cameras |
| 2. DevMate | Lab 3, Lab 4 | [`de-tai-2`](de-tai-2/README.md) | A multi-agent knowledge assistant for software companies: Corrective RAG, Jira actions with approval, and self-hosted Langfuse observability |

## Team

| Name | Student ID |
|---|---|
| Phan Gia Bảo | 25MS33061 |
| Nguyễn Nhật Anh | 25MS33063 |
| Trần Văn Bảo Thắng | 25MS33078 |
| Nguyễn Anh Việt | 25MS33082 |

## Run it

```bash
# Run each block from the repository root.
# Labs 1 and 2: simulated cameras, detection service and live page on http://localhost:8080
cd de-tai-1/lab1 && docker compose up --build      # 2 cameras
cd de-tai-1/lab2 && docker compose up --build      # 8 cameras, batched

# Labs 3 and 4: Langfuse on http://localhost:3000, DevMate on http://localhost:7860
cd de-tai-2
docker compose up -d
uv venv -p 3.11 venv && source venv/bin/activate && uv pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY and the Langfuse keys, see de-tai-2/README.md
python scripts/improve_router.py push --version v2   # once: publish the router prompt in Langfuse
python main.py
```

Each folder has its own README with the architecture, the tests and the measured results.
[`PLAN.md`](PLAN.md) is the original work plan.
