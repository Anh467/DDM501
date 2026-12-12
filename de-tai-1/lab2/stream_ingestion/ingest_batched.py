"""Multi-stream ingestion + client-side batching (Task 4).

TODO:
- Mô phỏng nhiều camera ảo (ví dụ mỗi camera là một video hoặc một nguồn RTSP).
- Queue frame theo camera (có giới hạn kích thước, bỏ frame cũ khi đầy).
- Gom tối đa BATCH_SIZE frame hoặc chờ tối đa MAX_WAIT_MS rồi gửi một DetectBatch.
- Reconnect khi một camera mất kết nối, không làm dừng các camera khác.
"""

from __future__ import annotations

BATCH_SIZE = 8
MAX_WAIT_MS = 50
NUM_VIRTUAL_CAMERAS = 8


def run_batched_ingestion(sources: list[str], target: str = "localhost:50051") -> None:
    """Chạy ingestion đa luồng và gửi batch. Chưa implement."""
    raise NotImplementedError("TODO: multi-stream batched ingestion")
