from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_JOB_UPDATABLE_COLUMNS = frozenset(
    {
        "status",
        "started_at",
        "finished_at",
        "total_discovered",
        "added",
        "updated",
        "deleted",
        "unchanged",
        "skipped",
        "warnings_json",
        "error",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_job_dict(row: sqlite3.Row) -> Dict[str, Any]:
    data = dict(row)
    raw_warnings = data.pop("warnings_json", "[]")
    try:
        parsed = json.loads(raw_warnings) if raw_warnings else []
        data["warnings"] = parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        data["warnings"] = []
    return data


class StateStore:
    """Thread-safe SQLite state store for document tracking, sync jobs, and sync_version."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.init_db()

    def init_db(self) -> None:
        """Create schema tables and seed initial metadata if absent."""
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    folder TEXT NOT NULL DEFAULT '',
                    mime_type TEXT NOT NULL DEFAULT '',
                    modified_time TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL DEFAULT '',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'indexed',
                    warning TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_content_hash
                ON documents(content_hash)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_status
                ON documents(status)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT DEFAULT '',
                    total_discovered INTEGER NOT NULL DEFAULT 0,
                    added INTEGER NOT NULL DEFAULT 0,
                    updated INTEGER NOT NULL DEFAULT 0,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    unchanged INTEGER NOT NULL DEFAULT 0,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT DEFAULT ''
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sync_meta (key, value)
                VALUES ('sync_version', '0')
                """
            )
            self._conn.commit()

    def get_sync_version(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM sync_meta WHERE key = 'sync_version'"
            ).fetchone()
            if row is None:
                return 0
            return int(row["value"])

    def bump_sync_version(self) -> int:
        """Atomically increment sync_version and return the new integer value."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO sync_meta (key, value)
                    VALUES ('sync_version', '1')
                    ON CONFLICT(key) DO UPDATE SET
                        value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
                    """
                )
                row = self._conn.execute(
                    "SELECT value FROM sync_meta WHERE key = 'sync_version'"
                ).fetchone()
                self._conn.commit()
                return int(row["value"])
            except Exception:
                self._conn.rollback()
                raise

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_documents(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY folder, file_name, doc_id",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM documents ORDER BY folder, file_name, doc_id"
                ).fetchall()
            return [dict(row) for row in rows]

    def upsert_document(self, doc: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, file_name, folder, mime_type, modified_time,
                    content_hash, chunk_count, status, warning, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    file_name = excluded.file_name,
                    folder = excluded.folder,
                    mime_type = excluded.mime_type,
                    modified_time = excluded.modified_time,
                    content_hash = excluded.content_hash,
                    chunk_count = excluded.chunk_count,
                    status = excluded.status,
                    warning = excluded.warning,
                    updated_at = excluded.updated_at
                """,
                (
                    doc["doc_id"],
                    doc["file_name"],
                    doc.get("folder", ""),
                    doc.get("mime_type", ""),
                    doc.get("modified_time", ""),
                    doc.get("content_hash", ""),
                    int(doc.get("chunk_count", 0)),
                    doc.get("status", "indexed"),
                    doc.get("warning", "") or "",
                    doc.get("updated_at") or _utc_now_iso(),
                ),
            )
            self._conn.commit()

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM documents WHERE doc_id = ?", (doc_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def find_by_content_hash(
        self, content_hash: str, exclude_doc_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if not content_hash:
            return None
        with self._lock:
            if exclude_doc_id is not None:
                row = self._conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE content_hash = ? AND status = 'indexed' AND doc_id != ?
                    LIMIT 1
                    """,
                    (content_hash, exclude_doc_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE content_hash = ? AND status = 'indexed'
                    LIMIT 1
                    """,
                    (content_hash,),
                ).fetchone()
            return dict(row) if row is not None else None

    def create_job(self, job_id: str) -> Dict[str, Any]:
        started_at = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sync_jobs (
                    job_id, status, started_at, finished_at,
                    total_discovered, added, updated, deleted,
                    unchanged, skipped, warnings_json, error
                ) VALUES (?, 'queued', ?, '', 0, 0, 0, 0, 0, 0, '[]', '')
                """,
                (job_id, started_at),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM sync_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _row_to_job_dict(row)

    def update_job(self, job_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        updates: Dict[str, Any] = {}
        for key, value in fields.items():
            if key == "warnings":
                updates["warnings_json"] = json.dumps(value if value is not None else [])
            elif key in _JOB_UPDATABLE_COLUMNS:
                updates[key] = value
            else:
                raise ValueError(f"Unknown sync_jobs field: {key!r}")

        with self._lock:
            if updates:
                assignments = ", ".join(f"{col} = ?" for col in updates)
                params: List[Any] = list(updates.values()) + [job_id]
                cur = self._conn.execute(
                    f"UPDATE sync_jobs SET {assignments} WHERE job_id = ?",
                    params,
                )
                self._conn.commit()
                if cur.rowcount == 0:
                    return None
            row = self._conn.execute(
                "SELECT * FROM sync_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _row_to_job_dict(row) if row is not None else None

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sync_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return _row_to_job_dict(row) if row is not None else None

    def get_latest_job(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sync_jobs ORDER BY started_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            return _row_to_job_dict(row) if row is not None else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()
