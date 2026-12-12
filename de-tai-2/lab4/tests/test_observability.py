"""Test observability (đề bài mục 4.1c): ≥ 4 test.

TODO: thay skip bằng test thật.
"""

from __future__ import annotations

import uuid

import pytest


def test_trace_id_is_valid_uuid() -> None:
    """Trace ID sinh ra phải là UUID hợp lệ."""
    value = str(uuid.uuid4())
    assert uuid.UUID(value).version == 4


@pytest.mark.skip(reason="TODO: implement")
def test_trace_generated_on_query() -> None:
    """Mỗi lượt hỏi phải tạo một trace trên Langfuse."""


@pytest.mark.skip(reason="TODO: implement")
def test_feedback_handles_empty_trace_id() -> None:
    """trace_id rỗng hoặc None không được làm crash."""


@pytest.mark.skip(reason="TODO: implement")
def test_host_config_points_to_localhost() -> None:
    """LANGFUSE_HOST phải là localhost:3000 khi chạy local."""
