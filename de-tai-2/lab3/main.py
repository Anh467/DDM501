"""Entrypoint: khởi động Gradio server để test tương tác (rubric mục 4.1e).

Chạy: python main.py
"""

from __future__ import annotations

from app.config import GRADIO_PORT
from app.ui import build_ui


def main() -> None:
    """Khởi động giao diện Gradio."""
    demo = build_ui()
    demo.launch(server_port=GRADIO_PORT)  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
