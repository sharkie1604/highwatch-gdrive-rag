from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from api import config as C
from connectors.gdrive import BaseDriveConnector, DriveFile
from connectors.state import StateStore
from embedding.client import embed_documents
from processing.chunker import chunk_document
from processing.extractor import extract_text
from search.opensearch_store import BaseVectorStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _display_path(folder: str, file_name: str) -> str:
    return f"{folder}/{file_name}" if folder else file_name


class SyncEngine:
    """Single-flight async incremental sync engine with SHA-256 deduplication."""

    def __init__(
        self,
        connector: BaseDriveConnector,
        state_store: StateStore,
        vector_store: BaseVectorStore,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        concurrency: Optional[int] = None,
    ) -> None:
        self.connector = connector
        self.state_store = state_store
        self.vector_store = vector_store
        self.embed_fn = embed_fn if embed_fn is not None else embed_documents
        self.concurrency = max(
            1, C.SYNC_CONCURRENCY if concurrency is None else concurrency
        )
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._hash_lock: Optional[asyncio.Lock] = None
        self._hash_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._active_job_id: Optional[str] = None
        self._active_task: Optional[asyncio.Task[None]] = None

    def _get_lock(self) -> asyncio.Lock:
        # Python 3.9 binds asyncio.Lock() to the loop at instantiation time.
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _get_hash_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._hash_lock is None or self._hash_lock_loop is not loop:
            self._hash_lock = asyncio.Lock()
            self._hash_lock_loop = loop
        return self._hash_lock

    async def trigger_sync(self) -> Tuple[Dict[str, Any], bool]:
        """Start an async sync job or return the active job if one is already running."""
        async with self._get_lock():
            if (
                self._active_task is not None
                and not self._active_task.done()
                and self._active_job_id is not None
            ):
                active_job = self.state_store.get_job(self._active_job_id)
                if active_job is not None:
                    return active_job, True

            job_id = uuid.uuid4().hex[:12]
            job = self.state_store.create_job(job_id)
            self._active_job_id = job_id
            self._active_task = asyncio.create_task(self._execute_sync(job_id))
            return job, False

    async def run_sync_and_wait(self) -> Dict[str, Any]:
        """Trigger a sync job, await completion, and return the final job record."""
        job, _ = await self.trigger_sync()
        task = self._active_task
        if task is not None:
            await task
        final_job = self.state_store.get_job(job["job_id"])
        return final_job if final_job is not None else job

    async def _execute_sync(self, job_id: str) -> None:
        try:
            self.state_store.update_job(job_id, status="running")
            await asyncio.to_thread(self.vector_store.ensure_index)

            files = await asyncio.to_thread(self.connector.list_files)
            files.sort(
                key=lambda f: (
                    1 if f.folder.lower().startswith("archive") else 0,
                    f.folder,
                    f.file_name,
                )
            )
            self.state_store.update_job(job_id, total_discovered=len(files))

            existing: Dict[str, Dict[str, Any]] = {
                d["doc_id"]: d for d in self.state_store.list_documents()
            }
            discovered_ids = {f.doc_id for f in files}

            added = 0
            updated = 0
            deleted = 0
            unchanged = 0
            skipped = 0
            warnings: List[Dict[str, Any]] = []
            index_changed = False
            batch_hashes: Dict[str, str] = {}
            semaphore = asyncio.Semaphore(self.concurrency)

            # Step A — Deletions
            for doc_id, prev in existing.items():
                if doc_id not in discovered_ids:
                    if prev.get("status") == "indexed":
                        await asyncio.to_thread(self.vector_store.delete_by_doc_id, doc_id)
                        deleted += 1
                        index_changed = True
                    self.state_store.delete_document(doc_id)

            async def process_one(f: DriveFile) -> None:
                nonlocal added, updated, unchanged, skipped, index_changed

                async with semaphore:
                    prev = existing.get(f.doc_id)

                    # Fast skip when metadata is identical
                    if (
                        prev is not None
                        and prev.get("modified_time") == f.modified_time
                        and prev.get("file_name") == f.file_name
                        and prev.get("folder") == f.folder
                    ):
                        unchanged += 1
                        return

                    # Download & extract (per-file fault isolation)
                    try:
                        raw_bytes = await asyncio.to_thread(
                            self.connector.download_file, f
                        )
                        res = await asyncio.to_thread(
                            extract_text, raw_bytes, f.file_name, f.mime_type
                        )
                    except Exception as exc:
                        reason = f"Download/extraction failed: {exc}"
                        if prev is not None and prev.get("status") == "indexed":
                            await asyncio.to_thread(
                                self.vector_store.delete_by_doc_id, f.doc_id
                            )
                            index_changed = True
                        self.state_store.upsert_document(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "mime_type": f.mime_type,
                                "modified_time": f.modified_time,
                                "content_hash": "",
                                "chunk_count": 0,
                                "status": "error",
                                "warning": reason,
                            }
                        )
                        warnings.append(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "status": "error",
                                "warning": reason,
                            }
                        )
                        skipped += 1
                        return

                    # Handle skipped / error extraction results
                    if res.status != "ok":
                        if prev is not None and prev.get("status") == "indexed":
                            await asyncio.to_thread(
                                self.vector_store.delete_by_doc_id, f.doc_id
                            )
                            index_changed = True
                        self.state_store.upsert_document(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "mime_type": f.mime_type,
                                "modified_time": f.modified_time,
                                "content_hash": res.content_hash,
                                "chunk_count": 0,
                                "status": res.status,
                                "warning": res.warning,
                            }
                        )
                        warnings.append(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "status": res.status,
                                "warning": res.warning,
                            }
                        )
                        skipped += 1
                        return

                    # Content unchanged despite updated timestamp
                    if (
                        prev is not None
                        and prev.get("status") == "indexed"
                        and prev.get("content_hash") == res.content_hash
                        and prev.get("folder") == f.folder
                        and prev.get("file_name") == f.file_name
                    ):
                        updated_meta = dict(prev)
                        updated_meta["modified_time"] = f.modified_time
                        updated_meta["updated_at"] = _utc_now_iso()
                        self.state_store.upsert_document(updated_meta)
                        unchanged += 1
                        return

                    # Atomic content-hash deduplication
                    reserved_hash = False
                    async with self._get_hash_lock():
                        dup_row = self.state_store.find_by_content_hash(
                            res.content_hash, exclude_doc_id=f.doc_id
                        )
                        dup_name: Optional[str] = None
                        if dup_row is not None:
                            dup_name = _display_path(
                                dup_row.get("folder", ""), dup_row.get("file_name", "")
                            )
                        elif res.content_hash in batch_hashes:
                            dup_name = batch_hashes[res.content_hash]

                        if dup_name is None:
                            batch_hashes[res.content_hash] = _display_path(
                                f.folder, f.file_name
                            )
                            reserved_hash = True

                    if dup_name is not None:
                        dup_warning = f"Duplicate content of {dup_name}"
                        if prev is not None and prev.get("status") == "indexed":
                            await asyncio.to_thread(
                                self.vector_store.delete_by_doc_id, f.doc_id
                            )
                            index_changed = True
                        self.state_store.upsert_document(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "mime_type": f.mime_type,
                                "modified_time": f.modified_time,
                                "content_hash": res.content_hash,
                                "chunk_count": 0,
                                "status": "duplicate",
                                "warning": dup_warning,
                            }
                        )
                        warnings.append(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "status": "duplicate",
                                "warning": dup_warning,
                            }
                        )
                        skipped += 1
                        return

                    # Chunk, embed, replace/upsert
                    try:
                        metadata = {
                            "doc_id": f.doc_id,
                            "file_name": f.file_name,
                            "folder": f.folder,
                            "mime_type": f.mime_type,
                            "modified_time": f.modified_time,
                            "content_hash": res.content_hash,
                            "source": f.source,
                        }
                        chunks = chunk_document(res.text, metadata)
                        vectors = await asyncio.to_thread(
                            self.embed_fn, [c["text"] for c in chunks]
                        )
                        if prev is not None and prev.get("status") == "indexed":
                            await asyncio.to_thread(
                                self.vector_store.delete_by_doc_id, f.doc_id
                            )
                        await asyncio.to_thread(
                            self.vector_store.upsert_chunks, chunks, vectors
                        )
                    except Exception as exc:
                        if reserved_hash:
                            async with self._get_hash_lock():
                                batch_hashes.pop(res.content_hash, None)
                        reason = f"Embedding/indexing failed: {exc}"
                        self.state_store.upsert_document(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "mime_type": f.mime_type,
                                "modified_time": f.modified_time,
                                "content_hash": res.content_hash,
                                "chunk_count": 0,
                                "status": "error",
                                "warning": reason,
                            }
                        )
                        warnings.append(
                            {
                                "doc_id": f.doc_id,
                                "file_name": f.file_name,
                                "folder": f.folder,
                                "status": "error",
                                "warning": reason,
                            }
                        )
                        skipped += 1
                        return

                    self.state_store.upsert_document(
                        {
                            "doc_id": f.doc_id,
                            "file_name": f.file_name,
                            "folder": f.folder,
                            "mime_type": f.mime_type,
                            "modified_time": f.modified_time,
                            "content_hash": res.content_hash,
                            "chunk_count": len(chunks),
                            "status": "indexed",
                            "warning": "",
                        }
                    )
                    if prev is not None and prev.get("status") == "indexed":
                        updated += 1
                    else:
                        added += 1
                    index_changed = True

            # Step B — Process non-Archive files before Archive for deterministic dedupe
            primary_files = [
                f for f in files if not f.folder.lower().startswith("archive")
            ]
            archive_files = [
                f for f in files if f.folder.lower().startswith("archive")
            ]

            await asyncio.gather(*(process_one(f) for f in primary_files))
            await asyncio.gather(*(process_one(f) for f in archive_files))

            # Step C — Bump sync_version only if indexed corpus changed
            if index_changed:
                self.state_store.bump_sync_version()

            self.state_store.update_job(
                job_id,
                status="completed",
                finished_at=_utc_now_iso(),
                added=added,
                updated=updated,
                deleted=deleted,
                unchanged=unchanged,
                skipped=skipped,
                warnings=warnings,
            )
        except Exception as exc:
            self.state_store.update_job(
                job_id,
                status="failed",
                finished_at=_utc_now_iso(),
                error=str(exc),
            )
        finally:
            self._active_job_id = None
