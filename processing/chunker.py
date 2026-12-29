from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from api import config as C

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_into_units(text: str) -> List[str]:
    units: List[str] = []
    for paragraph in re.split(r"\n{2,}", text.strip()):
        para = paragraph.strip()
        if not para:
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(para):
            sent = sentence.strip()
            if sent:
                units.append(sent)
    return units


def chunk_document(
    text: str,
    metadata: Dict[str, Any],
    target_words: Optional[int] = None,
    overlap_words: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Split normalized document text into overlapping metadata-stamped chunks."""
    if not text or not text.strip():
        return []

    target = max(1, C.CHUNK_TARGET_WORDS if target_words is None else target_words)
    overlap_raw = C.CHUNK_OVERLAP_WORDS if overlap_words is None else overlap_words
    overlap = max(0, min(overlap_raw, max(0, target - 1)))

    units = _split_into_units(text)
    if not units:
        return []

    chunk_texts: List[str] = []
    current_words: List[str] = []
    has_new_words = False

    for unit in units:
        unit_words = unit.split()
        if not unit_words:
            continue

        if len(unit_words) > target:
            if current_words and has_new_words:
                chunk_texts.append(" ".join(current_words))
                current_words = current_words[-overlap:] if overlap > 0 else []
                has_new_words = False

            stream = current_words + unit_words
            step = max(1, target - overlap)
            idx = 0
            while idx < len(stream):
                window = stream[idx : idx + target]
                if not window:
                    break
                if idx + target >= len(stream):
                    current_words = window
                    has_new_words = True
                    break
                chunk_texts.append(" ".join(window))
                idx += step
            continue

        if current_words and has_new_words and len(current_words) + len(unit_words) > target:
            chunk_texts.append(" ".join(current_words))
            carry = current_words[-overlap:] if overlap > 0 else []
            # If the next sentence nearly fills the chunk, trim carry so we stay within target.
            if len(carry) + len(unit_words) > target:
                keep = max(0, target - len(unit_words))
                carry = carry[-keep:] if keep > 0 else []
            current_words = carry + unit_words
            has_new_words = True
        else:
            current_words.extend(unit_words)
            has_new_words = True

    if current_words and has_new_words:
        chunk_texts.append(" ".join(current_words))

    doc_id = metadata["doc_id"]
    chunks: List[Dict[str, Any]] = []
    for idx, chunk_text in enumerate(chunk_texts):
        chunks.append(
            {
                "chunk_id": f"{doc_id}::chunk_{idx:04d}",
                "chunk_index": idx,
                "text": chunk_text,
                "doc_id": doc_id,
                "file_name": metadata["file_name"],
                "folder": metadata.get("folder", ""),
                "mime_type": metadata.get("mime_type", ""),
                "modified_time": metadata.get("modified_time", ""),
                "content_hash": metadata.get("content_hash", ""),
                "source": metadata.get("source", "gdrive"),
            }
        )
    return chunks
