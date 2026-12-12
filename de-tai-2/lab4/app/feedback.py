"""Gửi điểm đánh giá (👍 = 1.0, 👎 = 0.0) lên Langfuse theo trace_id (Task 4.2).

TODO:
- score_trace(trace_id, value, name="helpfulness") gọi Langfuse API.
- trace_id rỗng hoặc None -> bỏ qua và trả về False, không raise.
"""

from __future__ import annotations

THUMBS_UP = 1.0
THUMBS_DOWN = 0.0


def score_trace(trace_id: str | None, value: float, name: str = "helpfulness") -> bool:
    """Ghi score lên trace. Trả True nếu gửi thành công. Chưa implement."""
    if not trace_id:
        return False
    raise NotImplementedError("TODO: call Langfuse score API")
