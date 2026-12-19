"""Central configuration for DevMate, loaded from environment variables and ``.env``.

Owner: Nhật Anh (N1). Every module reads settings from here; never read ``os.environ``
directly in other modules.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

ROLES = ("employee", "manager", "admin")


def _env(name: str, default: str = "") -> str:
    """Return an environment variable stripped of whitespace, or ``default``."""
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _path(name: str, default: str) -> Path:
    """Return an environment path, resolved relative to the project root."""
    path = Path(_env(name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """All runtime settings of the application.

    Attributes:
        openai_api_key: OpenAI key; empty means offline (fake) mode.
        llm_provider: ``openai`` or ``fake`` (deterministic offline model for tests/demos).
        embedding_provider: ``openai`` or ``fake`` (hashing embeddings, no network).
        model_name: Chat model used by every agent.
        embedding_model: OpenAI embedding model.
        temperature: Sampling temperature of the chat model.
        data_path: Knowledge base text file.
        chroma_dir: Persistent Chroma directory.
        collection_name: Base name of the Chroma collection.
        retrieval_k: Number of chunks retrieved per query.
        router_confidence_threshold: Below this confidence the graph asks to clarify. The router
            reports 0.8 or more for clear questions and mostly 0.7 for vague messages.
        max_rewrites: Hard limit of Corrective RAG query rewrites.
        prompt_source: ``langfuse`` (Prompt Management) or ``local`` (files in prompts/).
        router_prompt_name: Name of the router prompt in Langfuse.
        router_prompt_version: Local router prompt version (``v1``, ``v2``...).
        langfuse_public_key: Langfuse public key.
        langfuse_secret_key: Langfuse secret key.
        langfuse_host: Langfuse server URL.
        agent_url: URL of the AG-UI endpoint the Gradio front end calls.
        server_host: Bind host of the FastAPI backend.
        server_port: Bind port of the FastAPI backend.
        agent_token: Secret shared by the chat server and the backend. Only a caller that sends
            it may name a role or use ``/admin/*``; everyone else has employee rights.
        auth_enabled: Require login on the Gradio UI.
        ui_port: Port of the Gradio UI.
        docs_dir: Folder of extra documents (PDF, Word, text); ``manager/`` holds manager-only.
        atlassian_url: Atlassian Cloud site, e.g. ``https://tekora.atlassian.net``.
        atlassian_email: Account e-mail used with the API token.
        atlassian_api_token: Atlassian API token; empty means the JSON simulator is used.
        atlassian_mock_dir: Folder of the JSON simulator (seed data + created tickets).
        jira_project_key: Jira project where the Action Agent creates tickets.
        jira_issue_type: Issue type of created tickets.
        jira_jql: JQL of the issues synced into the knowledge base.
        jira_max_issues: Maximum number of issues synced.
        confluence_spaces: Space keys synced into the knowledge base.
        confluence_manager_spaces: Space keys readable by managers and admins only.
        atlassian_sync_minutes: Background Jira/Confluence sync interval; 0 disables it.
        jira_live_lookup: Fetch issues named in a question (e.g. ``DEV-101``) live from Jira.
    """

    openai_api_key: str
    llm_provider: str
    embedding_provider: str
    model_name: str
    embedding_model: str
    temperature: float
    data_path: Path
    chroma_dir: Path
    collection_name: str
    retrieval_k: int
    router_confidence_threshold: float
    max_rewrites: int
    prompt_source: str
    router_prompt_name: str
    router_prompt_version: str
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str
    agent_url: str
    server_host: str
    server_port: int
    agent_token: str
    auth_enabled: bool
    ui_port: int
    docs_dir: Path
    atlassian_url: str
    atlassian_email: str
    atlassian_api_token: str
    atlassian_mock_dir: Path
    jira_project_key: str
    jira_issue_type: str
    jira_jql: str
    jira_max_issues: int
    confluence_spaces: tuple[str, ...]
    confluence_manager_spaces: tuple[str, ...]
    atlassian_sync_minutes: int
    jira_live_lookup: bool

    @property
    def langfuse_enabled(self) -> bool:
        """Return True when Langfuse keys are configured."""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def atlassian_enabled(self) -> bool:
        """Return True when a real Atlassian Cloud site is configured."""
        return bool(self.atlassian_url and self.atlassian_email and self.atlassian_api_token)


def _keys(name: str, default: str = "") -> tuple[str, ...]:
    """Return a comma-separated environment variable as upper-case keys."""
    return tuple(k.strip().upper() for k in _env(name, default).split(",") if k.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build the settings once per process (call ``get_settings.cache_clear()`` in tests)."""
    api_key = _env("OPENAI_API_KEY")
    default_provider = "openai" if api_key else "fake"
    return Settings(
        openai_api_key=api_key,
        llm_provider=_env("LLM_PROVIDER", default_provider).lower(),
        embedding_provider=_env("EMBEDDING_PROVIDER", default_provider).lower(),
        model_name=_env("MODEL_NAME", "gpt-4o-mini"),
        embedding_model=_env("EMBEDDING_MODEL", "text-embedding-3-small"),
        temperature=float(_env("TEMPERATURE", "0")),
        data_path=_path("DATA_PATH", "data/company_policies.txt"),
        chroma_dir=_path("CHROMA_DIR", "chroma_db"),
        collection_name=_env("CHROMA_COLLECTION", "tekora_policies"),
        retrieval_k=int(_env("RETRIEVAL_K", "4")),
        router_confidence_threshold=float(_env("ROUTER_CONFIDENCE_THRESHOLD", "0.75")),
        max_rewrites=int(_env("MAX_REWRITES", "2")),
        prompt_source=_env("PROMPT_SOURCE", "langfuse").lower(),
        router_prompt_name=_env("ROUTER_PROMPT_NAME", "devmate-router"),
        router_prompt_version=_env("ROUTER_PROMPT_VERSION", "v2"),
        langfuse_public_key=_env("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_env("LANGFUSE_SECRET_KEY"),
        langfuse_host=_env("LANGFUSE_HOST", "http://localhost:3000"),
        agent_url=_env("AGENT_URL", "http://localhost:8000/agent"),
        server_host=_env("SERVER_HOST", "127.0.0.1"),
        server_port=int(_env("SERVER_PORT", "8000")),
        agent_token=_env("AGENT_TOKEN"),
        auth_enabled=_env("AUTH_ENABLED", "true").lower() in ("1", "true", "yes"),
        ui_port=int(_env("UI_PORT", "7860")),
        docs_dir=_path("DOCS_DIR", "data/docs"),
        atlassian_url=_env("ATLASSIAN_URL").rstrip("/"),
        atlassian_email=_env("ATLASSIAN_EMAIL"),
        atlassian_api_token=_env("ATLASSIAN_API_TOKEN"),
        atlassian_mock_dir=_path("ATLASSIAN_MOCK_DIR", "data/mock_atlassian"),
        jira_project_key=_env("JIRA_PROJECT_KEY", "DEV").upper(),
        jira_issue_type=_env("JIRA_ISSUE_TYPE", "Task"),
        jira_jql=_env("JIRA_JQL"),
        jira_max_issues=int(_env("JIRA_MAX_ISSUES", "200")),
        confluence_spaces=_keys("CONFLUENCE_SPACES", "ENG,HR"),
        confluence_manager_spaces=_keys("CONFLUENCE_MANAGER_SPACES", "MGMT"),
        atlassian_sync_minutes=int(_env("ATLASSIAN_SYNC_MINUTES", "5")),
        jira_live_lookup=_env("JIRA_LIVE_LOOKUP", "true").lower() not in ("0", "false", "no"),
    )


def ensure_agent_token() -> None:
    """Create a token for this run when ``AGENT_TOKEN`` is not set.

    Enough when the backend and the chat run in one process (``python main.py``). Two separate
    processes need the same ``AGENT_TOKEN`` in ``.env``.
    """
    if not _env("AGENT_TOKEN"):
        os.environ["AGENT_TOKEN"] = secrets.token_urlsafe(32)
        get_settings.cache_clear()
