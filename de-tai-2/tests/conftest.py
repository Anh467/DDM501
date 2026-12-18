"""Shared fixtures: every test runs offline unless it is marked ``llm``.

The environment is fixed before any ``app`` module is imported: fake LLM, hashing
embeddings, local router prompt, a temporary Chroma directory, an empty documents folder and
the Jira/Confluence JSON simulator copied to a temporary folder (no real Atlassian calls).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

_REAL_KEY = os.environ.get("OPENAI_API_KEY", "")
if not _REAL_KEY:
    from dotenv import dotenv_values

    _REAL_KEY = (
        dotenv_values(os.path.join(os.path.dirname(__file__), "..", ".env")).get("OPENAI_API_KEY")
        or ""
    )

_MOCK_DIR = tempfile.mkdtemp(prefix="devmate-atlassian-")
for _seed in (Path(__file__).resolve().parent.parent / "data" / "mock_atlassian").glob("*.json"):
    if _seed.name != "jira_created.json":
        shutil.copy(_seed, _MOCK_DIR)

os.environ.update(
    {
        "LLM_PROVIDER": "fake",
        "EMBEDDING_PROVIDER": "fake",
        "PROMPT_SOURCE": "local",
        "ROUTER_PROMPT_VERSION": "v1",
        "CHROMA_DIR": tempfile.mkdtemp(prefix="devmate-chroma-"),
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
        "DOCS_DIR": tempfile.mkdtemp(prefix="devmate-docs-"),
        "ATLASSIAN_URL": "",
        "ATLASSIAN_EMAIL": "",
        "ATLASSIAN_API_TOKEN": "",
        "ATLASSIAN_MOCK_DIR": _MOCK_DIR,
        "JIRA_PROJECT_KEY": "DEV",
        "CONFLUENCE_SPACES": "ENG,HR",
        "CONFLUENCE_MANAGER_SPACES": "MGMT",
        "ATLASSIAN_SYNC_MINUTES": "0",
        "AGENT_TOKEN": "test-token",
    }
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``llm`` tests when no OpenAI key is available."""
    if _REAL_KEY:
        return
    skip = pytest.mark.skip(reason="needs OPENAI_API_KEY")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def real_llm():
    """A real ChatOpenAI model for tests marked ``llm``."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4o-mini"), temperature=0, api_key=_REAL_KEY
    )


@pytest.fixture(scope="session", autouse=True)
def _ingested() -> None:
    """Index the handbook once per test session (offline embeddings)."""
    from app import database

    database.ingest()
