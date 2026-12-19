"""Knowledge base tests: content, chunking, idempotent ingest, role filter (FR-01, FR-23)."""

from __future__ import annotations

import pytest

from app import database
from app.config import get_settings


def _text() -> str:
    return get_settings().data_path.read_text(encoding="utf-8")


def test_policy_file_has_required_facts():
    text = _text()
    assert "$150 per day" in text and "Lodging" in text  # travel per diem + lodging
    assert "6 months" in text and "2 days onsite" in text  # remote / hybrid
    assert "M3 MacBook Pro" in text and "every 3 years" in text  # equipment


def test_chunks_respect_size_and_keep_metadata():
    chunks = database.build_chunks(_text())
    assert chunks
    for chunk in chunks:
        meta = chunk.metadata
        body = chunk.page_content.split("\n", 1)[1]  # without the "[SEC-xx] Title" prefix
        assert len(body) <= database.CHUNK_SIZE
        assert meta["section_id"].startswith("SEC-")
        assert meta["access"] in ("all", "manager")
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_manager_sections_are_tagged():
    sections = {
        d.metadata["section_id"]: d.metadata["access"] for d in database.parse_sections(_text())
    }
    assert sections["SEC-01"] == "all"
    assert sections["SEC-11"] == "manager"


def test_ingest_twice_creates_no_duplicates():
    database.ingest()
    second = database.ingest()
    source = get_settings().data_path.name
    stored = database.get_vectorstore().get(where={"source": source}, include=[])["ids"]
    assert second["added"] == 0
    assert len(stored) == len(database.build_chunks(_text())) == len(set(stored))


def test_retrieve_returns_right_section():
    docs = database.retrieve("lodging hotel business travel per night", k=4)
    assert docs[0].metadata["section_id"] == "SEC-01"


def test_employee_cannot_retrieve_manager_sections():
    docs = database.retrieve("salary bands compensation review", k=10, role="employee")
    assert all(d.metadata["access"] == "all" for d in docs)


def test_manager_can_retrieve_manager_sections():
    docs = database.retrieve("salary bands compensation review", k=4, role="manager")
    assert "SEC-11" in {d.metadata["section_id"] for d in docs}


def test_unknown_role_falls_back_to_employee():
    assert database.normalize_role("hacker") == "employee"
    assert database.normalize_role("ADMIN") == "admin"
    assert database.access_filter(None) == {"access": "all"}


@pytest.mark.parametrize(
    ("question", "searched"),
    [
        ("What does a P1 incident mean at Tekora?", "What does a P1 incident mean?"),
        ("What is Tekora's gym membership reimbursement?", "What is gym membership reimbursement?"),
        ("Ở Tekora, P1 nghĩa là gì?", "P1 nghĩa là gì?"),
        ("Công ty Tekora Software quy định gì về mật khẩu?", "quy định gì về mật khẩu?"),
        ("How long is a sprint?", "How long is a sprint?"),
        ("Tekora", "Tekora"),
    ],
)
def test_the_company_name_is_not_searched(question: str, searched: str):
    """It is in most documents, so it pulled unrelated sections above the one with the answer."""
    assert database.search_text(question) == searched
