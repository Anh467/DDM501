"""Unit test cho router (rubric: ≥ 6 test).

TODO: thay skip bằng test thật, gọi router với các câu mẫu.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="TODO: implement")
def test_greeting_routes_to_general() -> None:
    """'Xin chào' phải route về general."""


@pytest.mark.skip(reason="TODO: implement")
def test_traffic_rule_routes_to_rag() -> None:
    """Câu hỏi về biển báo/luật phải route về rag."""


@pytest.mark.skip(reason="TODO: implement")
def test_math_routes_to_general() -> None:
    """Câu toán phải route về general."""


@pytest.mark.skip(reason="TODO: implement")
def test_out_of_scope_answers_no_info() -> None:
    """Câu ngoài tài liệu: RAG phải trả lời là không có thông tin."""


@pytest.mark.skip(reason="TODO: implement")
def test_empty_input_handled() -> None:
    """Input rỗng không được làm crash."""


@pytest.mark.skip(reason="TODO: implement")
def test_graph_terminates() -> None:
    """Graph phải kết thúc ở END, không lặp vô hạn."""
