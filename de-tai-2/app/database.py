"""Knowledge base: parse the handbook, chunk it, store it in Chroma and retrieve by role.

Owner: Bảo (B1, B9). Implements FR-01 and FR-23.

* Chunking uses ``RecursiveCharacterTextSplitter`` with chunk size 500 and overlap 50 (C3).
* Every chunk keeps the metadata of its section: ``section_id``, ``title`` and ``access``.
* Chunk IDs are deterministic, so running :func:`ingest` again never creates duplicates.
* :func:`retrieve` filters by access level inside the vector store query, so access
  control is enforced in the backend, not only hidden in the UI (NFR-10).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from functools import lru_cache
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

_SECTION_RE = re.compile(r"^##\s*\[(?P<id>[A-Z]+-\d+)\]\s*(?P<title>.+?)\s*$", re.MULTILINE)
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


def build_chunks(text: str, source: str = "company_policies.txt") -> list[Document]:
    """Chunk every section with RecursiveCharacterTextSplitter (500 / 50).

    The section title is prepended to every chunk so a chunk stays meaningful on its own.

    Args:
        text: Raw content of the handbook.
        source: File name stored in the metadata.

    Returns:
        Chunks with section metadata plus ``chunk_index`` and a deterministic ``chunk_id``.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[Document] = []
    for section in parse_sections(text, source):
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


def ingest(force: bool = False) -> dict[str, int]:
    """Load the handbook into Chroma without creating duplicates (FR-01).

    New chunks are added, chunks whose text changed are replaced, and chunks that no
    longer exist in the file are deleted.

    Args:
        force: Delete every stored chunk first and rebuild the collection.

    Returns:
        Counts with keys ``total``, ``added`` and ``deleted``.
    """
    settings = get_settings()
    text = settings.data_path.read_text(encoding="utf-8")
    chunks = build_chunks(text, source=settings.data_path.name)
    store = get_vectorstore()

    existing = set(store.get(include=[])["ids"])
    wanted = {c.metadata["chunk_id"]: c for c in chunks}
    stale = list(existing) if force else [i for i in existing if i not in wanted]
    if stale:
        store.delete(ids=stale)
        existing -= set(stale)
    new_ids = [i for i in wanted if i not in existing]
    if new_ids:
        store.add_documents([wanted[i] for i in new_ids], ids=new_ids)
    logger.info("Ingest: %d chunks, %d added, %d deleted", len(chunks), len(new_ids), len(stale))
    return {"total": len(chunks), "added": len(new_ids), "deleted": len(stale)}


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
    return store.similarity_search(query, k=k, filter=access_filter(role))


def format_docs(docs: list[Document]) -> str:
    """Join chunks into one context string for the prompt."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)
