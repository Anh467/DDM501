"""Cấu hình môi trường, đọc từ `.env` bằng python-dotenv (Task 1)."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
ROUTER_MODEL: str = os.getenv("ROUTER_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHROMA_DIR: str = os.getenv("CHROMA_DIR", "./chroma_db")
DATA_PATH: str = os.getenv("DATA_PATH", "./data/traffic_rules.txt")
GRADIO_PORT: int = int(os.getenv("GRADIO_PORT", "7860"))
