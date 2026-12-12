"""Benchmark latency và throughput theo batch size (Task 5.2).

TODO:
- Đo latency p50/p95 và FPS cho batch 1, 4, 8 (FP32 và FP16).
- Assert latency nằm trong ngưỡng đã ghi trong README (rubric 5%).
- Xuất bảng/biểu đồ FPS vs batch size vào reports/.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="TODO: implement benchmark")
def test_latency_batch_1() -> None:
    """Đo latency với batch size 1."""


@pytest.mark.skip(reason="TODO: implement benchmark")
def test_throughput_batch_8() -> None:
    """Đo throughput với batch size 8."""
