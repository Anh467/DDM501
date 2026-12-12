"""Giao diện Gradio (Task 6).

TODO:
- gr.Blocks với gr.Chatbot, gr.Textbox, nút Gửi và Xoá.
- respond(message, history): graph.invoke({"messages": [HumanMessage(content=message)]}).
- Thêm nhãn "[Routed via General Agent]" hoặc "[Routed via RAG Agent]" vào mỗi phản hồi.
- Bắt lỗi và hiển thị gr.Warning khi graph lỗi.
"""

from __future__ import annotations


def build_ui() -> object:
    """Tạo giao diện Gradio. Chưa implement."""
    raise NotImplementedError("TODO: build Gradio Blocks")
