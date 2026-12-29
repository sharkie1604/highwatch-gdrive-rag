from __future__ import annotations

from pathlib import Path

from connectors.state import StateStore


def test_sync_version_starts_at_zero_and_persists(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "state.db"
    store = StateStore(str(db_path))
    try:
        assert db_path.exists()
        assert store.get_sync_version() == 0
        assert store.bump_sync_version() == 1
        assert store.bump_sync_version() == 2
        assert store.get_sync_version() == 2
    finally:
        store.close()

    reopened = StateStore(str(db_path))
    try:
        assert reopened.get_sync_version() == 2
        assert reopened.bump_sync_version() == 3
    finally:
        reopened.close()


def test_document_crud_round_trip(tmp_path: Path) -> None:
    store = StateStore(str(tmp_path / "state.db"))
    try:
        assert store.get_document("doc-1") is None
        assert store.list_documents() == []

        store.upsert_document(
            {
                "doc_id": "doc-1",
                "file_name": "IT_Security_SOP.txt",
                "folder": "Policies",
                "mime_type": "text/plain",
                "modified_time": "2026-01-01T00:00:00Z",
                "content_hash": "hash-abc",
                "chunk_count": 4,
                "status": "indexed",
                "warning": "",
            }
        )
        store.upsert_document(
            {
                "doc_id": "doc-2",
                "file_name": "scanned.pdf",
                "folder": "Archive",
                "mime_type": "application/pdf",
                "modified_time": "2026-01-02T00:00:00Z",
                "content_hash": "hash-scan",
                "chunk_count": 0,
                "status": "skipped",
                "warning": "No extractable text (possibly scanned PDF)",
            }
        )

        fetched = store.get_document("doc-1")
        assert fetched is not None
        assert fetched["file_name"] == "IT_Security_SOP.txt"
        assert fetched["folder"] == "Policies"
        assert fetched["chunk_count"] == 4
        assert fetched["status"] == "indexed"
        assert fetched["updated_at"]

        assert len(store.list_documents()) == 2
        assert [d["doc_id"] for d in store.list_documents(status="indexed")] == ["doc-1"]
        assert [d["doc_id"] for d in store.list_documents(status="skipped")] == ["doc-2"]

        # Update existing record
        store.upsert_document(
            {
                "doc_id": "doc-1",
                "file_name": "IT_Security_SOP_v2.txt",
                "folder": "Policies",
                "mime_type": "text/plain",
                "modified_time": "2026-01-03T00:00:00Z",
                "content_hash": "hash-def",
                "chunk_count": 6,
                "status": "indexed",
            }
        )
        updated = store.get_document("doc-1")
        assert updated is not None
        assert updated["file_name"] == "IT_Security_SOP_v2.txt"
        assert updated["content_hash"] == "hash-def"
        assert updated["chunk_count"] == 6

        assert store.delete_document("doc-2") is True
        assert store.delete_document("doc-2") is False
        assert store.get_document("doc-2") is None
        assert len(store.list_documents()) == 1
    finally:
        store.close()


def test_find_by_content_hash_dedup_and_status_filtering(tmp_path: Path) -> None:
    store = StateStore(str(tmp_path / "state.db"))
    try:
        store.upsert_document(
            {
                "doc_id": "orig-1",
                "file_name": "IT_Security_SOP.txt",
                "folder": "IT",
                "content_hash": "sha256-same",
                "chunk_count": 3,
                "status": "indexed",
            }
        )
        store.upsert_document(
            {
                "doc_id": "dup-1",
                "file_name": "Copy of security steps FINAL(2).txt",
                "folder": "IT",
                "content_hash": "sha256-same",
                "chunk_count": 0,
                "status": "duplicate",
                "warning": "Duplicate of orig-1",
            }
        )
        store.upsert_document(
            {
                "doc_id": "err-1",
                "file_name": "broken.pdf",
                "folder": "IT",
                "content_hash": "sha256-err",
                "chunk_count": 0,
                "status": "error",
            }
        )

        # Finds the indexed canonical document
        match = store.find_by_content_hash("sha256-same")
        assert match is not None
        assert match["doc_id"] == "orig-1"

        # Respects exclude_doc_id (self-exclusion during re-sync)
        assert store.find_by_content_hash("sha256-same", exclude_doc_id="orig-1") is None
        dup_match = store.find_by_content_hash("sha256-same", exclude_doc_id="dup-1")
        assert dup_match is not None
        assert dup_match["doc_id"] == "orig-1"

        # Ignores non-indexed rows and empty hashes
        assert store.find_by_content_hash("sha256-err") is None
        assert store.find_by_content_hash("") is None
    finally:
        store.close()


def test_sync_jobs_and_warnings_serialization(tmp_path: Path) -> None:
    store = StateStore(str(tmp_path / "state.db"))
    try:
        assert store.get_latest_job() is None
        assert store.get_job("missing") is None
        assert store.update_job("missing", status="running") is None

        job1 = store.create_job("job-1")
        assert job1["job_id"] == "job-1"
        assert job1["status"] == "queued"
        assert job1["warnings"] == []

        warnings = [
            {
                "doc_id": "bad-1",
                "file_name": "corrupt.pdf",
                "reason": "Failed to open PDF",
            },
            {
                "doc_id": "scan-1",
                "file_name": "scan.pdf",
                "reason": "Insufficient extracted text",
            },
        ]
        updated = store.update_job(
            "job-1",
            status="completed",
            finished_at="2026-01-01T00:05:00Z",
            total_discovered=10,
            added=6,
            updated=1,
            deleted=1,
            unchanged=0,
            skipped=2,
            warnings=warnings,
        )
        assert updated is not None
        assert updated["status"] == "completed"
        assert updated["total_discovered"] == 10
        assert updated["added"] == 6
        assert updated["skipped"] == 2
        assert updated["warnings"] == warnings

        fetched = store.get_job("job-1")
        assert fetched is not None
        assert fetched["warnings"] == warnings
        assert isinstance(fetched["warnings"], list)

        job2 = store.create_job("job-2")
        assert job2["job_id"] == "job-2"
        latest = store.get_latest_job()
        assert latest is not None
        assert latest["job_id"] == "job-2"
    finally:
        store.close()
