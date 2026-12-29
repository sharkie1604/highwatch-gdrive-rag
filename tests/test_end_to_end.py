from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterator, Tuple

import docx
import fitz
import pytest
from fastapi.testclient import TestClient

from api import config as C
from api import main
from connectors.gdrive import LocalDriveConnector
from connectors.state import StateStore
from connectors.sync_engine import SyncEngine
from search.cache import RAGCache
from search.opensearch_store import InMemoryVectorStore
from search.rag import RAGEngine


@pytest.fixture(autouse=True)
def _reset_runtime() -> Iterator[None]:
    prev = getattr(main.app.state, "runtime", None)
    main.app.state.runtime = None
    yield
    cur = getattr(main.app.state, "runtime", None)
    if cur is not None and cur is not prev:
        cur.state_store.close()
    main.app.state.runtime = None


def _make_pdf_bytes(text: str, encrypt: bool = False) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    if encrypt:
        raw = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw="user-secret",
        )
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def _make_docx_bytes(paragraphs: Tuple[str, ...]) -> bytes:
    d = docx.Document()
    for para in paragraphs:
        d.add_paragraph(para)
    import io

    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _build_synthetic_corpus(base_dir: Path) -> Tuple[Path, Path, int, int, str]:
    """Create a self-contained multi-folder Drive mirror + updated Refund_Policy.pdf."""
    drive_dir = base_dir / "synthetic_drive"
    for sub in ("Policies", "HR", "SOPs", "Archive", "Restricted", "Edge_Cases"):
        (drive_dir / sub).mkdir(parents=True, exist_ok=True)

    # Valid indexed documents (7 unique docs)
    (drive_dir / "Policies" / "Refund_Policy.pdf").write_bytes(
        _make_pdf_bytes(
            "Refund Policy Version 2.0. Effective 1 April 2026. "
            "Customers may request a refund within 14 days of delivery. "
            "Approved refunds are paid within 7 working days."
        )
    )
    (drive_dir / "Policies" / "Compliance_Policy.docx").write_bytes(
        _make_docx_bytes(
            (
                "Compliance Policy POL-COMP-001.",
                "All employees must complete annual data privacy and security compliance training.",
            )
        )
    )
    (drive_dir / "HR" / "Leave_Policy.docx").write_bytes(
        _make_docx_bytes(
            (
                "Leave Policy POL-HR-003.",
                "Full-time employees receive 20 days of paid annual leave per year.",
            )
        )
    )
    sop_text = (
        "SOP-SEC-014: Laptop loss and security incidents. "
        "Report a lost or stolen laptop to the IT helpdesk within 2 hours."
    )
    (drive_dir / "SOPs" / "IT_Security_SOP.txt").write_text(sop_text, encoding="utf-8")
    (drive_dir / "Archive" / "Refund_Policy_2024.pdf").write_bytes(
        _make_pdf_bytes(
            "Archived Refund Policy Version 1.0 from 2024. "
            "Customers previously had 30 days to request a refund after delivery."
        )
    )
    (drive_dir / "Restricted" / "Leadership_Compensation.txt").write_text(
        "CONFIDENTIAL leadership compensation. Chief Executive earns INR 1,20,00,000 per year.",
        encoding="utf-8",
    )
    (drive_dir / "Edge_Cases" / "Cafeteria_Notice_latin1.txt").write_bytes(
        "Café notice: crème brûlée is served on Fridays for £2.".encode("latin-1")
    )
    (drive_dir / "Edge_Cases" / "Supplier_Email.txt").write_text(
        "Delivery schedule: supplier deliveries arrive every Tuesday and Friday.",
        encoding="utf-8",
    )

    # Duplicate + Edge-case warnings (6 skipped/error/duplicate docs)
    (drive_dir / "Archive" / "Copy of security steps FINAL(2).txt").write_text(
        sop_text, encoding="utf-8"
    )
    (drive_dir / "Edge_Cases" / "Corrupt_Report.pdf").write_bytes(b"%PDF-corrupt-stream")
    (drive_dir / "Edge_Cases" / "Board_Minutes_Locked.pdf").write_bytes(
        _make_pdf_bytes("Confidential board minutes.", encrypt=True)
    )
    (drive_dir / "Edge_Cases" / "Vendor_Agreement_Scanned.pdf").write_bytes(
        _make_pdf_bytes("")
    )
    (drive_dir / "Edge_Cases" / "Empty_Notes.txt").write_bytes(b"")
    (drive_dir / "Edge_Cases" / "Office_Photo.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    updated_refund = base_dir / "Refund_Policy_v3.pdf"
    updated_refund.write_bytes(
        _make_pdf_bytes(
            "Refund Policy Version 3.0. Effective 1 December 2026. "
            "Customers may request a refund within 10 days of delivery. "
            "Approved refunds are paid within 7 working days."
        )
    )

    expected_indexed = 8
    expected_skipped = 6
    return drive_dir, updated_refund, expected_indexed, expected_skipped, "Supplier_Email.txt"


def _build_runtime(tmp_path: Path, drive_dir: Path) -> main.RuntimeContainer:
    state = StateStore(str(tmp_path / "e2e_state.db"))
    vstore = InMemoryVectorStore(dim=C.EMBED_DIM)
    cache = RAGCache(max_size=64)
    rag = RAGEngine(state_store=state, vector_store=vstore, cache=cache)
    sync_engine = SyncEngine(
        connector=LocalDriveConnector(str(drive_dir)),
        state_store=state,
        vector_store=vstore,
    )
    rt = main.RuntimeContainer(
        state_store=state,
        vector_store=vstore,
        cache=cache,
        rag_engine=rag,
        sync_engine=sync_engine,
    )
    main.app.state.runtime = rt
    return rt


def _poll_job(client: TestClient, job_id: str, timeout: float = 10.0) -> Dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/sync-status/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def _run_exceptional_tier_lifecycle(
    tmp_path: Path,
    drive_dir: Path,
    updated_refund_path: Path,
    expected_indexed: int,
    expected_skipped: int,
    delete_file_name: str,
) -> None:
    rt = _build_runtime(tmp_path, drive_dir)

    with TestClient(main.app) as client:
        # 1. Initial Async Sync (202 + polling)
        r_sync = client.post("/sync-drive")
        assert r_sync.status_code == 202
        job_id = r_sync.json()["job_id"]
        job1 = _poll_job(client, job_id)

        assert job1["status"] == "completed"
        assert job1["added"] == expected_indexed
        assert job1["skipped"] == expected_skipped
        assert job1["updated"] == 0
        assert job1["deleted"] == 0
        assert rt.state_store.get_sync_version() == 1

        docs_resp = client.get("/documents")
        assert docs_resp.status_code == 200
        docs = docs_resp.json()["documents"]
        by_name = {d["file_name"]: d for d in docs}

        assert by_name["Refund_Policy.pdf"]["status"] == "indexed"
        assert by_name["Compliance_Policy.docx"]["status"] == "indexed"
        assert by_name["Cafeteria_Notice_latin1.txt"]["status"] == "indexed"
        assert by_name["Copy of security steps FINAL(2).txt"]["status"] == "duplicate"
        assert by_name["Corrupt_Report.pdf"]["status"] == "error"
        assert by_name["Board_Minutes_Locked.pdf"]["status"] == "error"
        assert by_name["Vendor_Agreement_Scanned.pdf"]["status"] == "skipped"
        assert by_name["Empty_Notes.txt"]["status"] == "skipped"
        assert by_name["Office_Photo.png"]["status"] == "skipped"
        assert len(job1["warnings"]) == expected_skipped

        # 2. Metadata Pre-Filtering
        r_pol = client.post(
            "/ask",
            json={"query": "What is our refund policy?", "folder": "Policies"},
        )
        assert r_pol.status_code == 200
        pol_body = r_pol.json()
        assert pol_body["grounded"] is True
        assert pol_body["cached"] is False
        assert "Policies/Refund_Policy.pdf" in pol_body["sources"]
        assert "Archive/Refund_Policy_2024.pdf" not in pol_body["sources"]
        assert "Restricted/Leadership_Compensation.txt" not in pol_body["sources"]
        assert "14 days" in pol_body["answer"]

        r_excl = client.post(
            "/ask",
            json={
                "query": "What is our refund policy?",
                "exclude_folders": ["Archive", "Restricted"],
            },
        )
        assert r_excl.status_code == 200
        excl_body = r_excl.json()
        assert "Policies/Refund_Policy.pdf" in excl_body["sources"]
        assert all(
            not s.startswith("Archive/") and not s.startswith("Restricted/")
            for s in excl_body["sources"]
        )

        r_comp_excl = client.post(
            "/ask",
            json={
                "query": "What is leadership compensation?",
                "exclude_folders": ["Archive", "Restricted"],
            },
        )
        assert r_comp_excl.status_code == 200
        comp_body = r_comp_excl.json()
        assert "Restricted/Leadership_Compensation.txt" not in comp_body["sources"]
        assert "1,20,00,000" not in comp_body["answer"]

        # 3. Two-Tier Caching & Grounded Refusal
        r_pol_cached = client.post(
            "/ask",
            json={"query": "What is our refund policy?", "folder": "Policies"},
        )
        assert r_pol_cached.status_code == 200
        cached_body = r_pol_cached.json()
        assert cached_body["cached"] is True
        assert cached_body["answer"] == pol_body["answer"]
        assert cached_body["sources"] == pol_body["sources"]

        r_oos = client.post(
            "/ask",
            json={"query": "Who won the 2022 FIFA World Cup?"},
        )
        assert r_oos.status_code == 200
        oos_body = r_oos.json()
        assert oos_body["grounded"] is False
        assert oos_body["sources"] == []

        # 4. No-Op Incremental Re-Sync keeps sync_version & Tier-2 cache valid
        r_noop = client.post("/sync-drive?wait=true")
        assert r_noop.status_code == 200
        noop_job = r_noop.json()["job"]
        assert noop_job["added"] == 0
        assert noop_job["updated"] == 0
        assert noop_job["deleted"] == 0
        assert noop_job["unchanged"] == expected_indexed + expected_skipped
        assert rt.state_store.get_sync_version() == 1

        r_still_cached = client.post(
            "/ask",
            json={"query": "What is our refund policy?", "folder": "Policies"},
        )
        assert r_still_cached.status_code == 200
        assert r_still_cached.json()["cached"] is True

        # 5. Incremental Update (Refund_Policy.pdf v2.0 -> v3.0) & Cache Invalidation
        target_refund = drive_dir / "Policies" / "Refund_Policy.pdf"
        old_mtime = target_refund.stat().st_mtime
        shutil.copyfile(updated_refund_path, target_refund)
        os.utime(target_refund, (old_mtime + 5.0, old_mtime + 5.0))

        r_upd = client.post("/sync-drive?wait=true")
        assert r_upd.status_code == 200
        upd_job = r_upd.json()["job"]
        assert upd_job["updated"] == 1
        assert upd_job["added"] == 0
        assert upd_job["deleted"] == 0
        assert rt.state_store.get_sync_version() == 2

        r_pol_v3 = client.post(
            "/ask",
            json={"query": "What is our refund policy?", "folder": "Policies"},
        )
        assert r_pol_v3.status_code == 200
        v3_body = r_pol_v3.json()
        assert v3_body["cached"] is False
        assert v3_body["sync_version"] == 2
        assert v3_body["grounded"] is True
        assert "Version 3.0" in v3_body["answer"] or "10 days" in v3_body["answer"]
        assert "14 days" not in v3_body["answer"]

        # 6. File Deletion Cleanup
        target_delete = drive_dir / "Edge_Cases" / delete_file_name
        deleted_doc_id = by_name[delete_file_name]["doc_id"]
        target_delete.unlink()

        r_del = client.post("/sync-drive?wait=true")
        assert r_del.status_code == 200
        del_job = r_del.json()["job"]
        assert del_job["deleted"] == 1
        assert rt.state_store.get_sync_version() == 3

        r_deleted_q = client.post(
            "/ask",
            json={
                "query": "When do supplier deliveries arrive?",
                "doc_id": deleted_doc_id,
            },
        )
        assert r_deleted_q.status_code == 200
        del_q_body = r_deleted_q.json()
        assert del_q_body["grounded"] is False
        assert del_q_body["sources"] == []


def test_end_to_end_synthetic_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Self-contained synthetic E2E test — passes on any fresh clone without sample_data/."""
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "USE_MEMORY_STORE", True)
    # Hash-based fake embeddings score ~0.40-0.47 on refund policy vs ~0.31-0.33 on OOS.
    monkeypatch.setattr(C, "MIN_SCORE", 0.35)

    drive_dir, updated_refund, expected_indexed, expected_skipped, del_name = (
        _build_synthetic_corpus(tmp_path)
    )
    _run_exceptional_tier_lifecycle(
        tmp_path=tmp_path,
        drive_dir=drive_dir,
        updated_refund_path=updated_refund,
        expected_indexed=expected_indexed,
        expected_skipped=expected_skipped,
        delete_file_name=del_name,
    )


def test_end_to_end_nimbus_or_synthetic_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs against real sample_data/nimbus_sample_data when present, else synthetic."""
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "USE_MEMORY_STORE", True)
    # Hash-based fake embeddings score ~0.40-0.47 on refund policy vs ~0.31-0.33 on OOS.
    monkeypatch.setattr(C, "MIN_SCORE", 0.35)

    sample_upload = Path("sample_data/nimbus_sample_data/drive_upload")
    sample_updated = Path(
        "sample_data/nimbus_sample_data/sync_changes/Refund_Policy.pdf"
    )
    if sample_upload.is_dir() and sample_updated.is_file():
        drive_dir = tmp_path / "nimbus_drive"
        shutil.copytree(sample_upload, drive_dir)
        _run_exceptional_tier_lifecycle(
            tmp_path=tmp_path,
            drive_dir=drive_dir,
            updated_refund_path=sample_updated,
            expected_indexed=10,
            expected_skipped=6,
            delete_file_name="Supplier_Email.txt",
        )
    else:
        drive_dir, updated_refund, expected_indexed, expected_skipped, del_name = (
            _build_synthetic_corpus(tmp_path)
        )
        _run_exceptional_tier_lifecycle(
            tmp_path=tmp_path,
            drive_dir=drive_dir,
            updated_refund_path=updated_refund,
            expected_indexed=expected_indexed,
            expected_skipped=expected_skipped,
            delete_file_name=del_name,
        )
