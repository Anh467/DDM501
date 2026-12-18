"""Knowledge base: parse the handbook, chunk it, store it in Chroma and retrieve by role.

Owner: Bảo (B1, B9). Implements FR-01 and FR-23.

* Chunking uses ``RecursiveCharacterTextSplitter`` with chunk size 500 and overlap 50 (C3).
* Every chunk keeps the metadata of its section: ``section_id``, ``title`` and ``access``.
* Chunk IDs are deterministic, so running :func:`ingest` again never creates duplicates.
* :func:`retrieve` filters by access level inside the vector store query, so access
  control is enforced in the backend, not only hidden in the UI (NFR-10).
* Besides the handbook, the store holds other sources, each tagged with ``source`` and synced
  independently by :func:`sync_source` (a sync only deletes stale chunks of its own source):

  - ``docs/<path>``: PDF / Word / text files in ``data/docs/`` (``manager/`` = manager-only),
    citation ID ``DOC-xxxxx``;
  - ``confluence``: Confluence pages, ID ``CONF-<page id>``, manager-only for the spaces in
    ``CONFLUENCE_MANAGER_SPACES``;
  - ``jira``: Jira issues, ID = issue key (``DEV-101``).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

logger = logging.getLogger(__name__)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

ACCESS_ALL = "all"
ACCESS_MANAGER = "manager"

# Which access levels each role may read. Unknown roles fall back to "employee".
ROLE_ACCESS: dict[str, tuple[str, ...]] = {
    "employee": (ACCESS_ALL,),
    "manager": (ACCESS_ALL, ACCESS_MANAGER),
    "admin": (ACCESS_ALL, ACCESS_MANAGER),
}

SECTION_ID_PATTERN = r"[A-Z][A-Z0-9]*-\d+"
_SECTION_RE = re.compile(
    rf"^##\s*\[(?P<id>{SECTION_ID_PATTERN})\]\s*(?P<title>.+?)\s*$", re.MULTILINE
)
SOURCE_CONFLUENCE = "confluence"
SOURCE_JIRA = "jira"
DOCS_SOURCE_PREFIX = "docs/"
# "at Tekora", "Tekora's", "công ty Tekora"
_COMPANY_RE = re.compile(
    r"\b(?:(?:at|in|for|from|ở|tại|của)\s+)?(?:công ty\s+)?Tekora(?:\s+Software)?(?:['’]s)?\b,?",
    re.IGNORECASE,
)
_ACCESS_RE = re.compile(r"^Access:\s*(?P<access>\w+)\s*$", re.MULTILINE | re.IGNORECASE)


def normalize_role(role: str | None) -> str:
    """Return a known role name; anything unknown is treated as ``employee``.

    Args:
        role: Role sent by the caller (may be None or mixed case).

    Returns:
        One of ``employee``, ``manager`` or ``admin``.
    """
    value = (role or "").strip().lower()
    return value if value in ROLE_ACCESS else "employee"


def parse_sections(text: str, source: str = "company_policies.txt") -> list[Document]:
    """Split the handbook into one Document per ``## [SEC-xx] Title`` section.

    Args:
        text: Raw content of the handbook.
        source: File name stored in the metadata.

    Returns:
        Documents whose metadata contains ``section_id``, ``title``, ``access`` and ``source``.
    """
    clean = "\n".join(line for line in text.splitlines() if not line.startswith("# "))
    matches = list(_SECTION_RE.finditer(clean))
    sections: list[Document] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(clean)
        body = clean[match.end() : end].strip()
        access_match = _ACCESS_RE.search(body)
        access = access_match.group("access").lower() if access_match else ACCESS_ALL
        if access not in (ACCESS_ALL, ACCESS_MANAGER):
            access = ACCESS_MANAGER  # unknown level: fail closed
        body = _ACCESS_RE.sub("", body).strip()
        sections.append(
            Document(
                page_content=body,
                metadata={
                    "section_id": match.group("id"),
                    "title": match.group("title"),
                    "access": access,
                    "source": source,
                },
            )
        )
    return sections


def chunk_sections(sections: list[Document]) -> list[Document]:
    """Chunk section documents with RecursiveCharacterTextSplitter (500 / 50).

    The section ID and title are prepended to every chunk so a chunk stays meaningful on its
    own and the RAG agent can cite it.

    Args:
        sections: One document per section with ``section_id``, ``title``, ``access`` and
            ``source`` metadata.

    Returns:
        Chunks with the section metadata plus ``chunk_index`` and a deterministic ``chunk_id``.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[Document] = []
    for section in sections:
        meta = section.metadata
        for index, piece in enumerate(splitter.split_text(section.page_content)):
            digest = hashlib.sha1(piece.encode("utf-8")).hexdigest()[:10]
            chunks.append(
                Document(
                    page_content=f"[{meta['section_id']}] {meta['title']}\n{piece}",
                    metadata={
                        **meta,
                        "chunk_index": index,
                        "chunk_id": f"{meta['section_id']}-{index}-{digest}",
                    },
                )
            )
    return chunks


def build_chunks(text: str, source: str = "company_policies.txt") -> list[Document]:
    """Chunk every handbook section with RecursiveCharacterTextSplitter (500 / 50).

    Args:
        text: Raw content of the handbook.
        source: File name stored in the metadata.

    Returns:
        Chunks with section metadata plus ``chunk_index`` and a deterministic ``chunk_id``.
    """
    return chunk_sections(parse_sections(text, source))


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings for offline mode and tests.

    Words and word bigrams are hashed into a fixed-size vector that is L2-normalised.
    Quality is far below OpenAI embeddings but keyword queries still retrieve the
    right section, which is enough for tests that must run without an API key.
    """

    _STOPWORDS = frozenset(
        "a an the of to in on for and or is are be what how do does i my we our at with "
        "can could should when where which who about tekora policy policies company".split()
    )

    def __init__(self, dimensions: int = 1024) -> None:
        """Create the embedder.

        Args:
            dimensions: Size of the output vector.
        """
        self.dimensions = dimensions

    def _tokens(self, text: str) -> list[str]:
        words = [w for w in re.findall(r"\w+", text.lower()) if w not in self._STOPWORDS]
        stems = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
        return stems + [f"{a}_{b}" for a, b in zip(stems, stems[1:], strict=False)]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in self._tokens(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed one query."""
        return self._embed(text)


def get_embeddings() -> Embeddings:
    """Return the embedding model configured by ``EMBEDDING_PROVIDER``."""
    settings = get_settings()
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
    return HashingEmbeddings()


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Open (or create) the persistent Chroma collection.

    The provider is part of the collection name, so switching between OpenAI and
    offline embeddings never mixes vectors of different sizes.
    """
    settings = get_settings()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=f"{settings.collection_name}_{settings.embedding_provider}",
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def _source_ids(store: Chroma, source: str) -> set[str]:
    return set(store.get(where={"source": source}, include=[])["ids"])


def sync_source(source: str, sections: list[Document], force: bool = False) -> dict[str, int]:
    """Make the chunks stored for ``source`` match ``sections`` (idempotent).

    New chunks are added, chunks whose text changed are replaced, and chunks of this source that
    no longer exist are deleted. Chunks of other sources are never touched.

    Args:
        source: Value of the ``source`` metadata, e.g. ``company_policies.txt`` or ``jira``.
        sections: Current sections of that source (``source`` metadata is overwritten).
        force: Delete every stored chunk of the source first.

    Returns:
        Counts with keys ``total``, ``added`` and ``deleted``.
    """
    for section in sections:
        section.metadata["source"] = source
    chunks = chunk_sections(sections)
    store = get_vectorstore()
    existing = _source_ids(store, source)
    wanted = {c.metadata["chunk_id"]: c for c in chunks}
    stale = list(existing) if force else [i for i in existing if i not in wanted]
    if stale:
        store.delete(ids=stale)
        existing -= set(stale)
    new_ids = [i for i in wanted if i not in existing]
    if new_ids:
        store.add_documents([wanted[i] for i in new_ids], ids=new_ids)
    logger.info(
        "Sync %s: %d chunks, %d added, %d deleted", source, len(chunks), len(new_ids), len(stale)
    )
    return {"total": len(chunks), "added": len(new_ids), "deleted": len(stale)}


def _add_counts(total: dict[str, int], part: dict[str, int]) -> dict[str, int]:
    return {key: total.get(key, 0) + part.get(key, 0) for key in ("total", "added", "deleted")}


def ingest(force: bool = False) -> dict[str, int]:
    """Load the handbook and the documents folder into Chroma without duplicates (FR-01).

    Confluence and Jira are synced separately by :func:`sync_atlassian`.

    Args:
        force: Delete the stored chunks of these sources first and rebuild them.

    Returns:
        Counts with keys ``total``, ``added`` and ``deleted``.
    """
    settings = get_settings()
    text = settings.data_path.read_text(encoding="utf-8")
    source = settings.data_path.name
    counts = sync_source(source, parse_sections(text, source), force=force)
    return _add_counts(counts, ingest_docs_dir(force=force))


# --------------------------------------------------------------------------- documents
def docs_access(relative_path: str) -> str:
    """Files under ``manager/`` in the documents folder are manager-only."""
    first = relative_path.replace("\\", "/").split("/", 1)[0].lower()
    return ACCESS_MANAGER if first == ACCESS_MANAGER else ACCESS_ALL


def document_sections(path: Path, relative_path: str) -> list[Document]:
    """Turn one PDF / Word / text file into a single section document."""
    from app.loaders import document_id, read_document

    return [
        Document(
            page_content=read_document(path),
            metadata={
                "section_id": document_id(relative_path),
                "title": path.name,
                "access": docs_access(relative_path),
            },
        )
    ]


def ingest_file(path: Path, force: bool = False) -> dict[str, Any]:
    """Index one file of the documents folder (PDF, Word, text).

    Args:
        path: File inside ``DOCS_DIR``.
        force: Rebuild its chunks.

    Returns:
        Counts plus ``source``, ``section_id`` and ``access``.

    Raises:
        app.loaders.UnsupportedDocumentError: Unsupported type or no extractable text.
    """
    settings = get_settings()
    relative = path.resolve().relative_to(settings.docs_dir.resolve()).as_posix()
    sections = document_sections(path, relative)
    counts = sync_source(DOCS_SOURCE_PREFIX + relative, sections, force=force)
    meta = sections[0].metadata
    return {
        **counts,
        "source": DOCS_SOURCE_PREFIX + relative,
        "section_id": meta["section_id"],
        "access": meta["access"],
    }


def ingest_docs_dir(force: bool = False) -> dict[str, int]:
    """Index every supported file of ``DOCS_DIR`` and forget files that were removed.

    Unreadable files are logged and skipped so one bad PDF never blocks the start-up.
    """
    from app.loaders import SUPPORTED_SUFFIXES, UnsupportedDocumentError

    settings = get_settings()
    folder = settings.docs_dir
    counts = {"total": 0, "added": 0, "deleted": 0}
    present: set[str] = set()
    files = sorted(folder.rglob("*")) if folder.exists() else []
    for path in files:
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            result = ingest_file(path, force=force)
        except Exception as exc:  # noqa: BLE001 - skip the bad file, keep the others
            if not isinstance(exc, UnsupportedDocumentError):
                logger.exception("Could not index %s", path)
            logger.warning("Skipped %s: %s", path.name, exc)
            continue
        present.add(result["source"])
        counts = _add_counts(counts, result)
    store = get_vectorstore()
    metadatas = store.get(include=["metadatas"])["metadatas"]
    gone = {
        m["source"]
        for m in metadatas
        if m
        and str(m.get("source", "")).startswith(DOCS_SOURCE_PREFIX)
        and m["source"] not in present
    }
    for source in gone:
        counts = _add_counts(counts, sync_source(source, []))
    return counts


# --------------------------------------------------------------------------- Jira / Confluence
def confluence_sections(
    pages: list[dict[str, Any]], manager_spaces: tuple[str, ...]
) -> list[Document]:
    """One section per Confluence page; pages of ``manager_spaces`` are manager-only."""
    from app.atlassian import CONFLUENCE_PREFIX

    sections = []
    for page in pages:
        if not page.get("text"):
            continue
        space = str(page.get("space", "")).upper()
        sections.append(
            Document(
                page_content=page["text"],
                metadata={
                    "section_id": f"{CONFLUENCE_PREFIX}-{page['id']}",
                    "title": f"Confluence {space}: {page.get('title', '')}",
                    "access": ACCESS_MANAGER if space in manager_spaces else ACCESS_ALL,
                    "url": page.get("url", ""),
                },
            )
        )
    return sections


def jira_sections(issues: list[dict[str, Any]]) -> list[Document]:
    """One section per Jira issue (status, owner, priority and description)."""
    sections = []
    for issue in issues:
        lines = [
            f"Jira issue {issue['key']}: {issue.get('summary', '')}",
            f"Type: {issue.get('issue_type', '')}. Status: {issue.get('status', '')}. "
            f"Priority: {issue.get('priority', '')}. Assignee: {issue.get('assignee', '')}.",
        ]
        if issue.get("labels"):
            lines.append(f"Labels: {', '.join(issue['labels'])}.")
        if issue.get("updated"):
            lines.append(f"Last updated: {str(issue['updated'])[:10]}.")
        if issue.get("description"):
            lines.append(issue["description"])
        sections.append(
            Document(
                page_content="\n".join(lines),
                metadata={
                    "section_id": issue["key"],
                    "title": f"Jira {issue['key']}: {issue.get('summary', '')}",
                    "access": ACCESS_ALL,
                    "url": issue.get("url", ""),
                },
            )
        )
    return sections


def sync_atlassian(
    client: Any | None = None,
    force: bool = False,
    sources: tuple[str, ...] = (SOURCE_CONFLUENCE, SOURCE_JIRA),
) -> dict[str, Any]:
    """Sync Confluence pages and Jira issues into the knowledge base.

    Args:
        client: :class:`app.atlassian.Atlassian` implementation; defaults to
            :func:`app.atlassian.get_atlassian` (real site or JSON simulator).
        force: Rebuild the chunks of both sources.
        sources: Which of ``confluence`` / ``jira`` to sync (e.g. only Jira after a ticket
            was created).

    Each source is synced on its own: if one fails (e.g. the token has Jira but not
    Confluence access) its stored chunks are kept and the other source still syncs.

    Returns:
        ``mode`` (``cloud`` or ``mock``) and, for ``confluence`` and ``jira``, either the
        sync counts or ``{"error": message}``.

    Raises:
        app.atlassian.AtlassianError: Both sources failed.
    """
    from app.atlassian import AtlassianError, get_atlassian

    settings = get_settings()
    atlassian = client or get_atlassian()
    result: dict[str, Any] = {"mode": atlassian.mode}
    errors: list[str] = []

    if SOURCE_CONFLUENCE in sources:
        _sync_confluence(atlassian, settings, force, result, errors)
    if SOURCE_JIRA in sources:
        _sync_jira(atlassian, settings, force, result, errors)

    if errors and len(errors) == len(sources):
        raise AtlassianError(" · ".join(errors))
    return result


def _sync_confluence(
    atlassian: Any, settings: Any, force: bool, result: dict[str, Any], errors: list[str]
) -> None:
    """Sync Confluence into ``result``; a failure is recorded, not raised."""
    from app.atlassian import AtlassianError

    try:
        spaces = settings.confluence_spaces + settings.confluence_manager_spaces
        sections = confluence_sections(
            atlassian.confluence_pages(spaces), settings.confluence_manager_spaces
        )
        result[SOURCE_CONFLUENCE] = sync_source(SOURCE_CONFLUENCE, sections, force=force)
    except AtlassianError as exc:
        logger.warning("Confluence sync failed: %s", exc)
        result[SOURCE_CONFLUENCE] = {"error": str(exc)}
        errors.append(f"Confluence: {exc}")


def _sync_jira(
    atlassian: Any, settings: Any, force: bool, result: dict[str, Any], errors: list[str]
) -> None:
    """Sync Jira into ``result``; a failure is recorded, not raised."""
    from app.atlassian import AtlassianError, default_jql

    try:
        issues = atlassian.jira_issues(default_jql(), settings.jira_max_issues)
        result[SOURCE_JIRA] = sync_source(SOURCE_JIRA, jira_sections(issues), force=force)
    except AtlassianError as exc:
        logger.warning("Jira sync failed: %s", exc)
        result[SOURCE_JIRA] = {"error": str(exc)}
        errors.append(f"Jira: {exc}")


def list_sources() -> list[dict[str, Any]]:
    """Summarise the stored chunks per source (Admin tab)."""
    metadatas = get_vectorstore().get(include=["metadatas"])["metadatas"]
    rows: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        source = str(meta.get("source", ""))
        row = rows.setdefault(
            source, {"source": source, "sections": set(), "chunks": 0, "access": set()}
        )
        row["sections"].add(meta.get("section_id", ""))
        row["chunks"] += 1
        row["access"].add(meta.get("access", ""))
    return [
        {
            "source": row["source"],
            "sections": len(row["sections"]),
            "chunks": row["chunks"],
            "access": ", ".join(sorted(row["access"])),
        }
        for row in sorted(rows.values(), key=lambda r: r["source"])
    ]


def access_filter(role: str | None) -> dict[str, Any]:
    """Build the Chroma ``where`` filter for a role.

    Args:
        role: Role of the current user.

    Returns:
        A Chroma metadata filter on the ``access`` field.
    """
    levels = ROLE_ACCESS[normalize_role(role)]
    if len(levels) == 1:
        return {"access": levels[0]}
    return {"access": {"$in": list(levels)}}


def search_text(question: str) -> str:
    """Return the question without the company's own name.

    The name is in most documents, so it says nothing about the topic and pulled unrelated
    sections above the one with the answer. The question stays as it is when little else is left.
    """
    words = _COMPANY_RE.sub(" ", question).split()
    return re.sub(r"\s+([?.!,])", r"\1", " ".join(words)) if len(words) > 2 else question


def retrieve(query: str, k: int = 4, role: str = "employee") -> list[Document]:
    """Return the ``k`` most similar chunks that the role is allowed to read.

    Args:
        query: Search query.
        k: Number of chunks to return.
        role: ``employee``, ``manager`` or ``admin``; unknown values act as ``employee``.

    Returns:
        Matching chunks; each has ``section_id``, ``title`` and ``access`` metadata.
    """
    store = get_vectorstore()
    if not store.get(limit=1, include=[])["ids"]:
        ingest()
    return store.similarity_search(search_text(query), k=k, filter=access_filter(role))


def format_docs(docs: list[Document]) -> str:
    """Join chunks into one context string for the prompt."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)
