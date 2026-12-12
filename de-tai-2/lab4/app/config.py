"""Cấu hình Langfuse và OpenAI từ `.env` (Task 1.4).

TODO: thêm kiểm tra LANGFUSE_HOST là URL hợp lệ (dùng cho test host validation).
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
ROUTER_VERSION_TAG: str = os.getenv("ROUTER_VERSION_TAG", "v1-router-gpt-4omini")
