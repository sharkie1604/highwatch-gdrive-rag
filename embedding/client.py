from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import List, Optional

import httpx
import numpy as np

from api import config as C

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TASK_PREFIX_RE = re.compile(r"^(?:search_document|search_query):\s*", re.IGNORECASE)


class LLMServiceError(RuntimeError):
    """Raised when Ollama embedding or chat endpoints fail or return malformed data."""


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1.0, norms)


def _fake_embed(texts: List[str], dim: int) -> np.ndarray:
    """Deterministic signed feature-hashing embeddings for offline tests/demos."""
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, raw_text in enumerate(texts):
        cleaned = _TASK_PREFIX_RE.sub("", raw_text or "").strip().lower()
        tokens = _TOKEN_RE.findall(cleaned)
        if not tokens and cleaned:
            tokens = [cleaned]
        if not tokens:
            continue

        counts = Counter(tokens)
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            hashed = int.from_bytes(digest, "little")
            bucket = hashed % dim
            sign = 1.0 if ((hashed >> 63) & 1) == 0 else -1.0
            weight = 1.0 + math.log(count)
            vectors[row_idx, bucket] += sign * weight

    return _l2_normalize(vectors).astype(np.float32, copy=False)


def embed_texts(
    texts: List[str],
    prefix: str = "",
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """Embed a list of texts into L2-normalized float32 vectors of shape (N, EMBED_DIM)."""
    if not texts:
        return np.empty((0, C.EMBED_DIM), dtype=np.float32)

    prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
    if C.FAKE_MODELS:
        return _fake_embed(prefixed, C.EMBED_DIM)

    bs = max(1, C.EMBED_BATCH_SIZE if batch_size is None else batch_size)
    url = f"{C.OLLAMA_URL}/api/embed"
    all_vectors: List[List[float]] = []

    for start in range(0, len(prefixed), bs):
        batch = prefixed[start : start + bs]
        try:
            resp = httpx.post(
                url,
                json={"model": C.EMBED_MODEL, "input": batch},
                timeout=120.0,
            )
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"Ollama embed request failed: {exc}") from exc

        if resp.status_code != 200:
            raise LLMServiceError(
                f"Ollama embed returned HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise LLMServiceError(f"Ollama embed returned invalid JSON: {exc}") from exc

        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise LLMServiceError(
                "Ollama embed response missing 'embeddings' or length mismatch"
            )
        for vec in embeddings:
            if not isinstance(vec, list) or not vec:
                raise LLMServiceError("Ollama embed response contains invalid vector")
        all_vectors.extend(embeddings)

    try:
        arr = np.asarray(all_vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise LLMServiceError(f"Failed to convert embeddings to float32 array: {exc}") from exc

    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise LLMServiceError(f"Unexpected embedding matrix shape: {arr.shape}")

    return _l2_normalize(arr).astype(np.float32, copy=False)


def embed_documents(
    texts: List[str],
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """Embed document chunks using the nomic-embed-text document prefix."""
    return embed_texts(texts, prefix="search_document: ", batch_size=batch_size)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string into a 1D L2-normalized float32 vector."""
    return embed_texts([query], prefix="search_query: ", batch_size=1)[0]


def _fake_chat_stub(user_prompt: str) -> str:
    lines = [line.strip() for line in (user_prompt or "").splitlines() if line.strip()]
    snippet_lines: List[str] = []
    for line in lines:
        lower = line.lower()
        if lower.startswith("question:") or lower.startswith("user question:"):
            break
        if lower in ("context:", "sources:", "retrieved context:"):
            continue
        snippet_lines.append(line)
        if sum(len(s) for s in snippet_lines) >= 280:
            break
    snippet = " ".join(snippet_lines)[:320].strip()
    if not snippet:
        snippet = "No context provided."
    return f"Based on the retrieved context: {snippet}"


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
) -> str:
    """Run chat completion against Ollama /api/chat (or deterministic stub in FAKE_MODELS)."""
    if C.FAKE_MODELS:
        return _fake_chat_stub(user_prompt)

    url = f"{C.OLLAMA_URL}/api/chat"
    body = {
        "model": C.CHAT_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 4096},
    }
    try:
        resp = httpx.post(url, json=body, timeout=180.0)
    except httpx.HTTPError as exc:
        raise LLMServiceError(f"Ollama chat request failed: {exc}") from exc

    if resp.status_code != 200:
        raise LLMServiceError(
            f"Ollama chat returned HTTP {resp.status_code}: {resp.text[:300]}"
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise LLMServiceError(f"Ollama chat returned invalid JSON: {exc}") from exc

    message = payload.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise LLMServiceError("Ollama chat response missing 'message.content' string")

    return content.strip()
