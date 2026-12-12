"""Test gRPC pipeline: happy path và edge case.

TODO (Task 5.3): tối thiểu các test sau
- payload ảnh hợp lệ -> trả về detections (có thể dùng mock model).
- payload rỗng -> INVALID_ARGUMENT.
- bytes hỏng -> INVALID_ARGUMENT.
- server không có -> ingestion reconnect / báo lỗi rõ ràng.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="TODO: implement")
def test_detect_happy_path() -> None:
    """Gửi ảnh hợp lệ và kiểm tra response."""


@pytest.mark.skip(reason="TODO: implement")
def test_detect_empty_payload() -> None:
    """Payload rỗng phải trả về lỗi INVALID_ARGUMENT."""
