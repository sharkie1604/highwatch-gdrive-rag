from __future__ import annotations

import hashlib
import io
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import List

import docx
import fitz

from api import config as C

PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TXT_MIME = "text/plain"
GOOGLE_DOC_MIME = "application/vnd.google-apps.document"


@dataclass
class ExtractionResult:
    status: str  # "ok", "skipped", or "error"
    text: str = ""
    warning: str = ""
    content_hash: str = ""
    encoding: str = ""
    page_count: int = 0


def normalize_text(text: str) -> str:
    """Normalize extracted text for stable chunking and embedding."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "".join(
        ch for ch in normalized if ch in ("\n", "\t") or unicodedata.category(ch) != "Cc"
    )
    cleaned_lines: List[str] = []
    for line in normalized.split("\n"):
        collapsed = re.sub(r"[ \t]+", " ", line).rstrip(" \t")
        cleaned_lines.append(collapsed)
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _detect_kind(file_name: str, mime_type: str) -> str:
    mime_lower = (mime_type or "").split(";")[0].strip().lower()
    ext = os.path.splitext(file_name or "")[1].lower()

    if mime_lower == PDF_MIME or ext == ".pdf":
        return "pdf"
    if mime_lower == DOCX_MIME or ext == ".docx":
        return "docx"
    if mime_lower in (TXT_MIME, GOOGLE_DOC_MIME) or ext == ".txt":
        return "txt"
    return "unsupported"


def _extract_pdf(raw_bytes: bytes, content_hash: str) -> ExtractionResult:
    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        return ExtractionResult(
            status="error",
            warning=f"Corrupt or unreadable PDF: {exc}",
            content_hash=content_hash,
        )

    try:
        if doc.is_encrypted or doc.needs_pass:
            return ExtractionResult(
                status="error",
                warning="Password-protected/encrypted PDF cannot be extracted",
                content_hash=content_hash,
                page_count=len(doc),
            )
        page_count = len(doc)
        pages_text = [page.get_text("text") for page in doc]
    except Exception as exc:
        return ExtractionResult(
            status="error",
            warning=f"Corrupt or unreadable PDF: {exc}",
            content_hash=content_hash,
        )
    finally:
        doc.close()

    cleaned = normalize_text("\n\n".join(pages_text))
    if len(cleaned) < C.MIN_EXTRACTED_CHARS:
        return ExtractionResult(
            status="skipped",
            warning=(
                f"No extractable text ({len(cleaned)} chars; "
                "likely scanned/image-only PDF)"
            ),
            content_hash=content_hash,
            page_count=page_count,
        )

    return ExtractionResult(
        status="ok",
        text=cleaned,
        content_hash=content_hash,
        encoding="utf-8",
        page_count=page_count,
    )


def _extract_docx(raw_bytes: bytes, content_hash: str) -> ExtractionResult:
    try:
        document = docx.Document(io.BytesIO(raw_bytes))
    except Exception as exc:
        return ExtractionResult(
            status="error",
            warning=f"Corrupt or unreadable DOCX: {exc}",
            content_hash=content_hash,
        )

    blocks: List[str] = []
    for paragraph in document.paragraphs:
        para_text = paragraph.text.strip()
        if para_text:
            blocks.append(para_text)

    for table in document.tables:
        for row in table.rows:
            row_cells: List[str] = []
            prev_text = None
            for cell in row.cells:
                cell_text = re.sub(r"\s+", " ", cell.text).strip()
                if not cell_text:
                    continue
                if cell_text == prev_text:
                    continue
                row_cells.append(cell_text)
                prev_text = cell_text
            if row_cells:
                blocks.append(" | ".join(row_cells))

    cleaned = normalize_text("\n\n".join(blocks))
    if not cleaned:
        return ExtractionResult(
            status="skipped",
            warning="DOCX contains no extractable text",
            content_hash=content_hash,
        )

    return ExtractionResult(
        status="ok",
        text=cleaned,
        content_hash=content_hash,
        encoding="utf-8",
        page_count=1,
    )


def _extract_txt(raw_bytes: bytes, content_hash: str) -> ExtractionResult:
    try:
        decoded = raw_bytes.decode("utf-8-sig")
        encoding = "utf-8"
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")
        encoding = "latin-1"

    cleaned = normalize_text(decoded)
    if not cleaned:
        return ExtractionResult(
            status="skipped",
            warning="Text file contains only whitespace",
            content_hash=content_hash,
            encoding=encoding,
        )

    return ExtractionResult(
        status="ok",
        text=cleaned,
        content_hash=content_hash,
        encoding=encoding,
        page_count=1,
    )


def extract_text(
    raw_bytes: bytes,
    file_name: str,
    mime_type: str = "",
) -> ExtractionResult:
    """Extract normalized text from PDF, DOCX, TXT, or exported Google Docs bytes.

    Never raises for malformed/unsupported file contents; always returns a
    structured ExtractionResult with status in {"ok", "skipped", "error"}.
    """
    content_hash = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else ""
    kind = _detect_kind(file_name, mime_type)

    if kind == "unsupported":
        ext = os.path.splitext(file_name or "")[1].lower()
        return ExtractionResult(
            status="skipped",
            warning=f"Unsupported file type ({mime_type or ext})",
            content_hash=content_hash,
        )

    if len(raw_bytes) == 0:
        return ExtractionResult(
            status="skipped",
            warning="Empty file (0 bytes)",
            content_hash="",
        )

    if kind == "pdf":
        return _extract_pdf(raw_bytes, content_hash)
    if kind == "docx":
        return _extract_docx(raw_bytes, content_hash)
    return _extract_txt(raw_bytes, content_hash)
