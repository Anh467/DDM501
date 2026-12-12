"""Khởi tạo vector store Chroma từ tài liệu (Task 2).

TODO:
- Đọc DATA_PATH.
- RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).
- Embedding (OpenAIEmbeddings) và Chroma persistent tại CHROMA_DIR.
- Expose hàm retrieve(query, k) -> list[Document].
"""

from __future__ import annotations


class KnowledgeBase:
    """Bọc vector store và retriever của tài liệu nội bộ."""

    def __init__(self) -> None:
        """Khởi tạo store. Chưa implement."""

    def retrieve(self, query: str, k: int = 4) -> list[str]:
        """Trả về k chunk liên quan nhất. Chưa implement."""
        raise NotImplementedError("TODO: implement retriever")
