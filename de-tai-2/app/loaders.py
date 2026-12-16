"""Read uploaded documents (PDF, Word, text, Markdown) into plain text.

Owner: Bảo. Used by :func:`app.database.ingest_file` for files in ``data/docs/`` and for files
uploaded from the Admin tab.

* PDF: ``pypdf`` text extraction, one block per page (scanned PDFs without a text layer give
  no text and are rejected with a clear error; OCR is out of scope).
* Word: ``python-docx`` paragraphs and table rows (``.docx`` only, not the old ``.doc``).
* ``.txt`` / ``.md``: read as UTF-8.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

SUPPORTED_SUFFIXES = (".pdf", ".docx", ".txt", ".md")
DOC_PREFIX = "DOC"


class UnsupportedDocumentError(ValueError):
    """The file type is not supported or the file has no extractable text."""


def read_pdf(path: Path) -> str:
    """Extract the text of every page of a PDF."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception as exc:  # noqa: BLE001 - pypdf raises many error types
        raise UnsupportedDocumentError(f"Không đọc được PDF {path.name}: {exc}") from exc
    return "\n\n".join(page for page in pages if page)


def read_docx(path: Path) -> str:
    """Extract paragraphs and table rows of a Word ``.docx`` file."""
    import docx

    try:
        document = docx.Document(str(path))
    except Exception as exc:  # noqa: BLE001 - python-docx raises zipfile/lxml errors
        raise UnsupportedDocumentError(f"Không đọc được Word {path.name}: {exc}") from exc
    lines = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                lines.append(" | ".join(dict.fromkeys(cells)))
    return "\n".join(lines)


def read_document(path: Path) -> str:
    """Return the plain text of a supported document.

    Args:
        path: File to read.

    Returns:
        The text, with runs of blank lines collapsed.

    Raises:
        UnsupportedDocumentError: Unknown extension, or no text could be extracted.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = read_pdf(path)
    elif suffix == ".docx":
        text = read_docx(path)
    elif suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        raise UnsupportedDocumentError(
            f"{path.name}: chỉ hỗ trợ {', '.join(SUPPORTED_SUFFIXES)} (file .doc cũ hãy lưu lại "
            "thành .docx)."
        )
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        raise UnsupportedDocumentError(
            f"{path.name}: không có chữ để đọc (PDF scan cần OCR, chưa hỗ trợ)."
        )
    return text


def document_id(relative_path: str) -> str:
    """Stable citation ID such as ``DOC-48213`` for a file path inside the docs folder."""
    number = int(hashlib.sha1(relative_path.lower().encode("utf-8")).hexdigest()[:8], 16)
    return f"{DOC_PREFIX}-{number % 100000:05d}"


def safe_filename(name: str) -> str:
    """Strip directories and unsafe characters from an uploaded file name."""
    base = Path(name).name
    stem, suffix = Path(base).stem, Path(base).suffix.lower()
    stem = re.sub(r"[^\w.\- ]+", "_", stem, flags=re.UNICODE).strip(" ._") or "document"
    return f"{stem[:100]}{suffix}"
