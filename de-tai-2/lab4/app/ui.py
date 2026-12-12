"""Gradio UI của Lab 4: Lab 3 + trace_id trong gr.State + nút 👍 / 👎 (Task 4).

TODO:
- Mỗi lượt hỏi: sinh trace_id (tracing.new_trace_id), lưu vào gr.State.
- session_id: UUID cố định theo tab Gradio (gr.State riêng).
- Nút 👍 gọi feedback.score_trace(trace_id, 1.0); 👎 gọi với 0.0.
- Hiển thị nhãn route như Lab 3.
"""

from __future__ import annotations


def build_ui() -> object:
    """Tạo giao diện Gradio có feedback. Chưa implement."""
    raise NotImplementedError("TODO: build Gradio UI with feedback")
