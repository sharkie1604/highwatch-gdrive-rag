from __future__ import annotations

import os
from typing import Tuple

from dotenv import load_dotenv

load_dotenv()


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip() == "1"


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _get_extensions(name: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    items = []
    for part in raw.split(","):
        ext = part.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        items.append(ext)
    return tuple(items) if items else default


# Google Drive / Source
GDRIVE_SERVICE_ACCOUNT_FILE: str = os.getenv(
    "GDRIVE_SERVICE_ACCOUNT_FILE", "credentials/service_account.json"
)
GDRIVE_FOLDER_ID: str = os.getenv("GDRIVE_FOLDER_ID", "")
LOCAL_DRIVE_DIR: str = os.getenv("LOCAL_DRIVE_DIR", "")
SUPPORTED_EXTENSIONS: Tuple[str, ...] = _get_extensions(
    "SUPPORTED_EXTENSIONS", (".pdf", ".docx", ".txt")
)

# Models (Ollama)
OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL: str = os.getenv("CHAT_MODEL", "llama3.1:8b")
EMBED_DIM: int = _get_int("EMBED_DIM", 768)
EMBED_BATCH_SIZE: int = _get_int("EMBED_BATCH_SIZE", 16)
FAKE_MODELS: bool = _get_bool("FAKE_MODELS", False)

# OpenSearch & Storage
OPENSEARCH_URL: str = os.getenv("OPENSEARCH_URL", "http://localhost:9200").rstrip("/")
OPENSEARCH_INDEX: str = os.getenv("OPENSEARCH_INDEX", "highwatch_chunks")
USE_MEMORY_STORE: bool = _get_bool("USE_MEMORY_STORE", False)
DATA_DIR: str = os.getenv("DATA_DIR", "data")
STATE_DB_PATH: str = os.getenv("STATE_DB_PATH", os.path.join(DATA_DIR, "state.db"))

# Chunking, Retrieval, Sync & Caching
CHUNK_TARGET_WORDS: int = _get_int("CHUNK_TARGET_WORDS", 180)
CHUNK_OVERLAP_WORDS: int = _get_int("CHUNK_OVERLAP_WORDS", 35)
MIN_EXTRACTED_CHARS: int = _get_int("MIN_EXTRACTED_CHARS", 50)
TOP_K: int = _get_int("TOP_K", 5)
MIN_SCORE: float = _get_float("MIN_SCORE", 0.45)
SYNC_CONCURRENCY: int = _get_int("SYNC_CONCURRENCY", 4)
CACHE_MAX_SIZE: int = _get_int("CACHE_MAX_SIZE", 256)
