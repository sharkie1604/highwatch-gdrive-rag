from __future__ import annotations

import asyncio
import os
import shutil
import time
from pathlib import Path
from typing import List

import numpy as np
import pytest

from api import config as C
from connectors.gdrive import LocalDriveConnector
from connectors.state import StateStore
from connectors.sync_engine import SyncEngine
from embedding.client import chat_completion, embed_documents, embed_query, embed_texts
from search.opensearch_store import InMemoryVectorStore, OpenSearchStore, _build_filter_clause


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b))


def test_fake_embedding_client_and_chat_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)

    empty = embed_texts([])
    assert empty.shape == (0, C.EMBED_DIM)
    assert empty.dtype == np.float32

    docs = [
        "Customers may request a refund within 14 days of delivery.",
        "Laptop loss and security incidents must be reported to IT helpdesk.",
        "Cafeteria menu serves creme brulee on Fridays for visitors.",
    ]
    mat = embed_documents(docs, batch_size=2)
    assert mat.shape == (3, C.EMBED_DIM)
    assert mat.dtype == np.float32
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    q = embed_query("refund policy delivery days")
    assert q.shape == (C.EMBED_DIM,)
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5

    sim_related = _cosine(mat[0], q)
    sim_unrelated = _cosine(mat[2], q)
    assert sim_related > sim_unrelated

    reply = chat_completion(
        "Answer only from context.",
        "Context:\nRefunds are processed within 7 working days.\nQuestion: When are refunds paid?",
    )
    assert "7 working days" in reply


def test_in_memory_vector_store_hybrid_and_prefilters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    store = InMemoryVectorStore(dim=C.EMBED_DIM)

    chunks = [
        {
            "chunk_id": "d1::chunk_0000",
            "chunk_index": 0,
            "doc_id": "d1",
            "file_name": "Refund_Policy.pdf",
            "folder": "Policies",
            "mime_type": "application/pdf",
            "text": "Refund policy: customers may request a refund within 14 days of delivery.",
        },
        {
            "chunk_id": "d2::chunk_0000",
            "chunk_index": 0,
            "doc_id": "d2",
            "file_name": "Refund_Policy_2024.pdf",
            "folder": "Archive",
            "mime_type": "application/pdf",
            "text": "Archived refund policy allowed refund within 30 days of delivery.",
        },
        {
            "chunk_id": "d3::chunk_0000",
            "chunk_index": 0,
            "doc_id": "d3",
            "file_name": "Leadership_Compensation.txt",
            "folder": "Restricted",
            "mime_type": "text/plain",
            "text": "Executive bonus and refund allowance details for leadership.",
        },
    ]
    vecs = embed_documents([c["text"] for c in chunks])
    assert store.upsert_chunks(chunks, vecs) == 3
    assert store.count() == 3

    q = embed_query("refund policy delivery days")
    hits_all = store.search("refund policy delivery days", q, top_k=5)
    assert len(hits_all) == 3
    assert {"score", "dense_score", "bm25_score"} <= set(hits_all[0].keys())
    # Both Policies (d1) and Archive (d2) match all query terms and outrank Restricted (d3).
    assert hits_all[0]["doc_id"] in {"d1", "d2"}
    assert hits_all[-1]["doc_id"] == "d3"
    assert hits_all[0]["score"] >= hits_all[1]["score"] >= hits_all[2]["score"]

    hits_pol = store.search(
        "refund policy delivery days", q, top_k=5, filters={"folder": "Policies"}
    )
    assert [h["doc_id"] for h in hits_pol] == ["d1"]

    hits_excl = store.search(
        "refund policy delivery days",
        q,
        top_k=5,
        filters={"exclude_folders": ["Archive", "Restricted"]},
    )
    assert [h["doc_id"] for h in hits_excl] == ["d1"]

    hits_file = store.search(
        "refund", q, top_k=5, filters={"file_name": "Refund_Policy_2024.pdf"}
    )
    assert [h["doc_id"] for h in hits_file] == ["d2"]

    assert store.delete_by_doc_id("d2") == 1
    assert store.count() == 2


def test_sync_engine_full_incremental_lifecycle_and_single_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_upload = Path("sample_data/nimbus_sample_data/drive_upload")
    sample_updated_refund = Path(
        "sample_data/nimbus_sample_data/sync_changes/Refund_Policy.pdf"
    )
    if not sample_upload.is_dir() or not sample_updated_refund.is_file():
        pytest.skip("sample_data/nimbus_sample_data not present")

    monkeypatch.setattr(C, "FAKE_MODELS", True)

    drive_dir = tmp_path / "drive"
    shutil.copytree(sample_upload, drive_dir)
    state = StateStore(str(tmp_path / "state.db"))
    vstore = InMemoryVectorStore(dim=C.EMBED_DIM)
    connector = LocalDriveConnector(str(drive_dir))

    embed_calls: List[int] = []

    def counting_embed(texts: List[str]) -> np.ndarray:
        embed_calls.append(len(texts))
        return embed_documents(texts)

    engine = SyncEngine(
        connector=connector,
        state_store=state,
        vector_store=vstore,
        embed_fn=counting_embed,
        concurrency=4,
    )

    try:
        # Pass 1 — Initial Sync
        job1 = asyncio.run(engine.run_sync_and_wait())
        assert job1["status"] == "completed"
        assert job1["total_discovered"] == 16
        assert job1["added"] == 10
        assert job1["updated"] == 0
        assert job1["deleted"] == 0
        assert job1["unchanged"] == 0
        assert job1["skipped"] == 6
        assert state.get_sync_version() == 1

        warned_names = {w["file_name"] for w in job1["warnings"]}
        assert warned_names == {
            "Corrupt_Report.pdf",
            "Board_Minutes_Locked.pdf",
            "Vendor_Agreement_Scanned.pdf",
            "Empty_Notes.txt",
            "Office_Photo.png",
            "Copy of security steps FINAL(2).txt",
        }
        dup_warn = [
            w
            for w in job1["warnings"]
            if w["file_name"] == "Copy of security steps FINAL(2).txt"
        ][0]
        assert dup_warn["status"] == "duplicate"
        assert "SOPs/IT_Security_SOP.txt" in dup_warn["warning"]

        # Pass 2 — No-Op Re-Sync
        embed_calls.clear()
        job2 = asyncio.run(engine.run_sync_and_wait())
        assert job2["status"] == "completed"
        assert job2["added"] == 0
        assert job2["updated"] == 0
        assert job2["deleted"] == 0
        assert job2["unchanged"] == 16
        assert len(embed_calls) == 0
        assert state.get_sync_version() == 1

        # Pass 3 — Incremental Update with sync_changes/Refund_Policy.pdf
        target_refund = drive_dir / "Policies" / "Refund_Policy.pdf"
        old_mtime = target_refund.stat().st_mtime
        shutil.copyfile(sample_updated_refund, target_refund)
        os.utime(target_refund, (old_mtime + 5.0, old_mtime + 5.0))

        embed_calls.clear()
        job3 = asyncio.run(engine.run_sync_and_wait())
        assert job3["status"] == "completed"
        assert job3["updated"] == 1
        assert job3["added"] == 0
        assert job3["deleted"] == 0
        assert len(embed_calls) == 1
        assert state.get_sync_version() == 2

        q = embed_query("refund policy window days version")
        pol_hits = vstore.search(
            "refund policy window days version",
            q,
            top_k=5,
            filters={"folder": "Policies"},
        )
        assert pol_hits
        assert pol_hits[0]["file_name"] == "Refund_Policy.pdf"
        assert "10 days" in pol_hits[0]["text"]
        assert "Version 3.0" in pol_hits[0]["text"]
        assert "14 days" not in pol_hits[0]["text"]

        # Pass 4 — Deletion
        supplier_path = drive_dir / "Edge_Cases" / "Supplier_Email.txt"
        supplier_doc = [
            d for d in state.list_documents() if d["file_name"] == "Supplier_Email.txt"
        ][0]
        supplier_path.unlink()

        job4 = asyncio.run(engine.run_sync_and_wait())
        assert job4["status"] == "completed"
        assert job4["deleted"] == 1
        assert state.get_sync_version() == 3

        sq = embed_query("delivery schedule Tuesday Friday supplier")
        supplier_hits = vstore.search(
            "delivery schedule Tuesday Friday",
            sq,
            top_k=5,
            filters={"doc_id": supplier_doc["doc_id"]},
        )
        assert supplier_hits == []
    finally:
        state.close()


def test_sync_engine_single_flight_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    drive_dir = tmp_path / "single_flight_drive"
    drive_dir.mkdir()
    (drive_dir / "doc1.txt").write_text("Single flight concurrency test document.", encoding="utf-8")

    state = StateStore(str(tmp_path / "sf.db"))
    vstore = InMemoryVectorStore(dim=C.EMBED_DIM)
    connector = LocalDriveConnector(str(drive_dir))

    def slow_embed(texts: List[str]) -> np.ndarray:
        time.sleep(0.15)
        return embed_documents(texts)

    engine = SyncEngine(
        connector=connector,
        state_store=state,
        vector_store=vstore,
        embed_fn=slow_embed,
        concurrency=2,
    )

    async def _run() -> None:
        job_a, running_a = await engine.trigger_sync()
        job_b, running_b = await engine.trigger_sync()
        assert running_a is False
        assert running_b is True
        assert job_b["job_id"] == job_a["job_id"]
        assert engine._active_task is not None
        await engine._active_task
        final = state.get_job(job_a["job_id"])
        assert final is not None
        assert final["status"] == "completed"
        assert final["added"] == 1

    try:
        asyncio.run(_run())
    finally:
        state.close()


def test_opensearch_filter_clause_builder() -> None:
    clause, has_filter = _build_filter_clause(
        {
            "folder": "Policies",
            "exclude_folders": ["Archive", "Restricted"],
            "file_name": "Refund_Policy.pdf",
            "mime_type": "application/pdf",
        }
    )
    assert has_filter is True
    assert {"term": {"folder": "Policies"}} in clause["filter"]
    assert {"term": {"file_name": "Refund_Policy.pdf"}} in clause["filter"]
    assert {"term": {"mime_type": "application/pdf"}} in clause["filter"]
    assert clause["must_not"] == [{"terms": {"folder": ["Archive", "Restricted"]}}]

    empty_clause, empty_flag = _build_filter_clause({})
    assert empty_clause == {}
    assert empty_flag is False

    # Verify OpenSearchStore translates Lucene cosinesimil score back to cosine similarity
    os_store = OpenSearchStore(url="http://localhost:9200", index_name="test_idx", dim=4)
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_client.indices.exists.return_value = True
    mock_client.search.side_effect = [
        {
            "hits": {
                "hits": [
                    {
                        "_id": "c1",
                        "_score": 0.9,  # (1 + 0.8) / 2 -> dense_score = 0.8
                        "_source": {
                            "chunk_id": "c1",
                            "doc_id": "d1",
                            "folder": "Policies",
                            "text": "Refund within 10 days.",
                        },
                    }
                ]
            }
        },
        {
            "hits": {
                "hits": [
                    {
                        "_id": "c1",
                        "_score": 4.2,
                        "_source": {
                            "chunk_id": "c1",
                            "doc_id": "d1",
                            "folder": "Policies",
                            "text": "Refund within 10 days.",
                        },
                    }
                ]
            }
        },
    ]
    os_store.client = mock_client
    hits = os_store.search(
        "refund",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=5,
        filters={"folder": "Policies", "exclude_folders": ["Archive"]},
    )
    assert len(hits) == 1
    assert hits[0]["dense_score"] == 0.8
    assert hits[0]["bm25_score"] == 1.0
    assert hits[0]["score"] == round(0.75 * 0.8 + 0.25 * 1.0, 4)
    # Confirm k-NN query included the pre-filter clause and excluded embedding from _source
    knn_call_body = mock_client.search.call_args_list[0].kwargs["body"]
    assert knn_call_body["_source"] == {"excludes": ["embedding"]}
    assert "filter" in knn_call_body["query"]["knn"]["embedding"]
