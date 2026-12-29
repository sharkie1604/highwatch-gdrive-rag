from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import docx
import fitz
import pytest

from connectors.gdrive import (
    GOOGLE_DOC_MIME,
    GOOGLE_FOLDER_MIME,
    DriveFile,
    GoogleDriveConnector,
    LocalDriveConnector,
)
from processing.chunker import chunk_document
from processing.extractor import extract_text, normalize_text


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


def _make_docx_bytes(paragraphs: List[str], rows: List[List[str]]) -> bytes:
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if rows:
        table = d.add_table(rows=len(rows), cols=len(rows[0]))
        for r_idx, row in enumerate(rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
        # Merge first two cells on the last row if possible to test adjacent dedupe
        if len(rows) >= 2 and len(rows[0]) >= 2:
            merged = table.cell(len(rows) - 1, 0).merge(table.cell(len(rows) - 1, 1))
            merged.text = "Merged Value"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _make_fake_drive_service(pages_by_query: Dict[str, List[Dict[str, Any]]]) -> MagicMock:
    service = MagicMock()
    files_api = service.files.return_value

    def list_side_effect(**kwargs: Any) -> MagicMock:
        req = MagicMock()
        key = f"{kwargs['q']}|{kwargs.get('pageToken') or ''}"
        req.execute.return_value = pages_by_query[key]
        return req

    files_api.list.side_effect = list_side_effect
    files_api.export_media.return_value = MagicMock(name="export_req")
    files_api.get_media.return_value = MagicMock(name="get_req")
    return service


def test_gdrive_connector_recursive_pagination_and_download() -> None:
    pages = {
        "'root' in parents and trashed = false|": {
            "nextPageToken": "tok-2",
            "files": [
                {
                    "id": "f-pol",
                    "name": "Policies",
                    "mimeType": GOOGLE_FOLDER_MIME,
                    "modifiedTime": "2026-01-01T00:00:00Z",
                },
                {
                    "id": "doc-root",
                    "name": "Overview Doc",
                    "mimeType": GOOGLE_DOC_MIME,
                    "modifiedTime": "2026-01-02T00:00:00Z",
                },
            ],
        },
        "'root' in parents and trashed = false|tok-2": {
            "files": [
                {
                    "id": "pdf-root",
                    "name": "Guide.pdf",
                    "mimeType": "application/pdf",
                    "modifiedTime": "2026-01-03T00:00:00Z",
                    "size": "4096",
                }
            ]
        },
        "'f-pol' in parents and trashed = false|": {
            "files": [
                {
                    "id": "sub-it",
                    "name": "IT",
                    "mimeType": GOOGLE_FOLDER_MIME,
                    "modifiedTime": "2026-01-04T00:00:00Z",
                }
            ]
        },
        "'sub-it' in parents and trashed = false|": {
            "files": [
                {
                    "id": "txt-sop",
                    "name": "SOP.txt",
                    "mimeType": "text/plain",
                    "modifiedTime": "2026-01-05T00:00:00Z",
                    "size": "512",
                }
            ]
        },
    }

    fake_service = _make_fake_drive_service(pages)
    connector = GoogleDriveConnector(
        service_account_file="unused.json",
        folder_id="root",
        service_factory=lambda: fake_service,
    )

    files = connector.list_files()
    assert [(f.folder, f.file_name, f.doc_id) for f in files] == [
        ("", "Guide.pdf", "pdf-root"),
        ("", "Overview Doc", "doc-root"),
        ("Policies/IT", "SOP.txt", "txt-sop"),
    ]
    assert files[0].size == 4096

    def fake_downloader(buf: io.BytesIO, request: Any) -> MagicMock:
        dl = MagicMock()
        payload = b"exported-text" if request is fake_service.files.return_value.export_media.return_value else b"%PDF-bytes"
        def next_chunk() -> Any:
            buf.write(payload)
            return (None, True)
        dl.next_chunk.side_effect = next_chunk
        return dl

    with patch("connectors.gdrive.MediaIoBaseDownload", side_effect=fake_downloader):
        gdoc_bytes = connector.download_file(files[1])
        pdf_bytes = connector.download_file(files[0])

    assert gdoc_bytes == b"exported-text"
    assert pdf_bytes == b"%PDF-bytes"
    fake_service.files.return_value.export_media.assert_called_once_with(
        fileId="doc-root", mimeType="text/plain"
    )
    fake_service.files.return_value.get_media.assert_called_once_with(
        fileId="pdf-root", supportsAllDrives=True
    )


def test_local_drive_connector_listing_hidden_skip_and_stable_doc_id(tmp_path: Path) -> None:
    (tmp_path / ".hidden_dir").mkdir()
    (tmp_path / ".hidden_dir" / "secret.txt").write_text("hidden", encoding="utf-8")
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x01")
    root_file = tmp_path / "README.txt"
    root_file.write_text("Root readme", encoding="utf-8")
    pol_dir = tmp_path / "Policies"
    pol_dir.mkdir()
    policy_file = pol_dir / "Policy.txt"
    policy_file.write_text("Version 1", encoding="utf-8")

    connector = LocalDriveConnector(str(tmp_path))
    files_v1 = connector.list_files()
    assert [(f.folder, f.file_name) for f in files_v1] == [
        ("", "README.txt"),
        ("Policies", "Policy.txt"),
    ]
    assert files_v1[1].mime_type == "text/plain"
    assert files_v1[1].source == "gdrive"
    assert connector.download_file(files_v1[1]) == b"Version 1"

    old_id = files_v1[1].doc_id
    policy_file.write_text("Version 2 with updated policy text", encoding="utf-8")
    files_v2 = connector.list_files()
    assert files_v2[1].doc_id == old_id
    assert connector.download_file(files_v2[1]) == b"Version 2 with updated policy text"

    with pytest.raises(FileNotFoundError):
        LocalDriveConnector(str(tmp_path / "does_not_exist"))


def test_extract_text_synthetic_formats_and_edge_cases() -> None:
    # Valid PDF
    valid_pdf = _make_pdf_bytes(
        "Highwatch AI Security Policy: All laptops must use full-disk encryption and MFA."
    )
    res_pdf = extract_text(valid_pdf, "Security.pdf", "application/pdf")
    assert res_pdf.status == "ok"
    assert "full-disk encryption" in res_pdf.text
    assert res_pdf.page_count == 1
    assert res_pdf.content_hash

    # Corrupt PDF
    res_corrupt = extract_text(b"%PDF-not-really-a-pdf", "Broken.pdf", "application/pdf")
    assert res_corrupt.status == "error"
    assert "Corrupt" in res_corrupt.warning

    # Encrypted PDF
    locked_pdf = _make_pdf_bytes("Confidential board notes.", encrypt=True)
    res_locked = extract_text(locked_pdf, "Locked.pdf", "application/pdf")
    assert res_locked.status == "error"
    assert "encrypted" in res_locked.warning.lower() or "password" in res_locked.warning.lower()

    # Blank / scanned PDF
    blank_pdf = _make_pdf_bytes("")
    res_blank = extract_text(blank_pdf, "Scan.pdf", "application/pdf")
    assert res_blank.status == "skipped"
    assert "scanned" in res_blank.warning.lower()

    # Valid DOCX with paragraphs + table + merged cell
    docx_bytes = _make_docx_bytes(
        paragraphs=["Compliance Overview", "Follow all guidelines."],
        rows=[["Control", "Owner", "Status"], ["MFA", "IT", "Active"]],
    )
    res_docx = extract_text(docx_bytes, "Policy.docx")
    assert res_docx.status == "ok"
    assert "Compliance Overview" in res_docx.text
    assert "Control | Owner | Status" in res_docx.text
    assert res_docx.text.count("Merged Value") == 1

    # Corrupt DOCX
    res_bad_docx = extract_text(b"not-a-zip", "Broken.docx")
    assert res_bad_docx.status == "error"

    # UTF-8 TXT & Google Doc MIME
    res_utf8 = extract_text("Hello world!\r\n\r\n\r\nSecond\t\tline.".encode("utf-8"), "Note.txt")
    assert res_utf8.status == "ok"
    assert res_utf8.encoding == "utf-8"
    assert res_utf8.text == "Hello world!\n\nSecond line."

    res_gdoc = extract_text(b"Exported Google Doc body.", "Handbook", GOOGLE_DOC_MIME)
    assert res_gdoc.status == "ok"

    # Latin-1 TXT
    latin1_bytes = "Café menu: crème brûlée £2.".encode("latin-1")
    res_latin1 = extract_text(latin1_bytes, "Menu.txt", "text/plain")
    assert res_latin1.status == "ok"
    assert res_latin1.encoding == "latin-1"
    assert "Café" in res_latin1.text
    assert "£2" in res_latin1.text

    # Empty & whitespace TXT
    res_empty = extract_text(b"", "Empty.txt", "text/plain")
    assert res_empty.status == "skipped"
    assert res_empty.content_hash == ""

    res_ws = extract_text(b"   \n\t  \n", "Spaces.txt", "text/plain")
    assert res_ws.status == "skipped"

    # Unsupported PNG
    res_png = extract_text(b"\x89PNG\r\n\x1a\nfake", "Photo.png", "image/png")
    assert res_png.status == "skipped"
    assert "Unsupported" in res_png.warning

    # Normalization removes control chars and collapses blanks
    assert normalize_text("a\x00b   c\r\n\r\n\r\nd  ") == "ab c\n\nd"


def test_chunk_document_overlap_hard_split_short_and_metadata() -> None:
    meta = {
        "doc_id": "abc123",
        "file_name": "Handbook.pdf",
        "folder": "HR",
        "mime_type": "application/pdf",
        "modified_time": "2026-01-01T00:00:00Z",
        "content_hash": "deadbeef",
        "source": "gdrive",
    }

    assert chunk_document("   ", meta) == []

    # Short doc emits 1 chunk with full metadata
    short_chunks = chunk_document("Cafeteria serves lunch from noon to two.", meta)
    assert len(short_chunks) == 1
    c0 = short_chunks[0]
    assert c0["chunk_id"] == "abc123::chunk_0000"
    assert c0["chunk_index"] == 0
    assert c0["doc_id"] == "abc123"
    assert c0["file_name"] == "Handbook.pdf"
    assert c0["folder"] == "HR"
    assert c0["mime_type"] == "application/pdf"
    assert c0["modified_time"] == "2026-01-01T00:00:00Z"
    assert c0["content_hash"] == "deadbeef"
    assert c0["source"] == "gdrive"

    # Overlapping sentence-level chunking carries tail words forward
    sentences = [f"Sentence{i} has several informative policy words here." for i in range(12)]
    text = " ".join(sentences)
    chunks = chunk_document(text, meta, target_words=20, overlap_words=6)
    assert len(chunks) >= 3
    for i in range(len(chunks) - 1):
        prev_tail = chunks[i]["text"].split()[-6:]
        next_words = chunks[i + 1]["text"].split()
        # At least a portion of the tail overlaps into the start of the next chunk
        overlap_count = sum(1 for w in prev_tail if w in next_words[:10])
        assert overlap_count >= 1
    assert chunks[1]["chunk_id"] == "abc123::chunk_0001"

    # Oversized single sentence hard-splits with exact target window and overlap
    long_sentence = " ".join(f"w{i}" for i in range(55))
    split_chunks = chunk_document(long_sentence, meta, target_words=20, overlap_words=5)
    assert len(split_chunks) >= 3
    assert split_chunks[0]["text"].split()[-5:] == split_chunks[1]["text"].split()[:5]
    for ch in split_chunks:
        assert len(ch["text"].split()) <= 20


def test_real_nimbus_sample_data_pipeline() -> None:
    sample_root = Path("sample_data/nimbus_sample_data/drive_upload")
    if not sample_root.is_dir():
        pytest.skip("sample_data/nimbus_sample_data/drive_upload not present")

    connector = LocalDriveConnector(str(sample_root))
    files = connector.list_files()
    by_name: Dict[str, DriveFile] = {f.file_name: f for f in files}

    valid_files = [
        "Compliance_Policy.docx",
        "Leave_Policy.docx",
        "Employee_Handbook.pdf",
        "Travel_Expense_Policy.pdf",
        "Refund_Policy.pdf",
        "Refund_Policy_2024.pdf",
        "IT_Security_SOP.txt",
        "Leadership_Compensation.txt",
        "Supplier_Email.txt",
        "Cafeteria_Notice_latin1.txt",
    ]
    for name in valid_files:
        fmeta = by_name[name]
        res = extract_text(connector.download_file(fmeta), fmeta.file_name, fmeta.mime_type)
        assert res.status == "ok", f"{name} failed: {res.warning}"
        chunks = chunk_document(
            res.text,
            {
                "doc_id": fmeta.doc_id,
                "file_name": fmeta.file_name,
                "folder": fmeta.folder,
                "mime_type": fmeta.mime_type,
                "modified_time": fmeta.modified_time,
                "content_hash": res.content_hash,
                "source": fmeta.source,
            },
        )
        assert len(chunks) >= 1, f"{name} produced no chunks"

    for err_name in ["Corrupt_Report.pdf", "Board_Minutes_Locked.pdf"]:
        fmeta = by_name[err_name]
        res = extract_text(connector.download_file(fmeta), fmeta.file_name, fmeta.mime_type)
        assert res.status == "error"
        assert res.warning

    for skip_name in ["Vendor_Agreement_Scanned.pdf", "Empty_Notes.txt", "Office_Photo.png"]:
        fmeta = by_name[skip_name]
        res = extract_text(connector.download_file(fmeta), fmeta.file_name, fmeta.mime_type)
        assert res.status == "skipped"
        assert res.warning

    # Exact content-hash duplicate detection between SOPs and Archive copies
    sop = by_name["IT_Security_SOP.txt"]
    dup = by_name["Copy of security steps FINAL(2).txt"]
    res_sop = extract_text(connector.download_file(sop), sop.file_name, sop.mime_type)
    res_dup = extract_text(connector.download_file(dup), dup.file_name, dup.mime_type)
    assert res_sop.status == "ok" and res_dup.status == "ok"
    assert res_sop.content_hash == res_dup.content_hash


def test_gdrive_connector_full_drive_scan_and_max_files() -> None:
    folder_q = f"mimeType = '{GOOGLE_FOLDER_MIME}' and trashed = false"
    file_q = f"mimeType != '{GOOGLE_FOLDER_MIME}' and trashed = false"
    pages = {
        f"{folder_q}|": {
            "nextPageToken": "fp-2",
            "files": [
                {"id": "fid-pol", "name": "Policies", "parents": ["root"]},
                {"id": "fid-arc", "name": "Archive", "parents": ["root"]},
            ],
        },
        f"{folder_q}|fp-2": {
            "files": [
                {"id": "fid-res", "name": "Restricted", "parents": ["root"]},
            ]
        },
        f"{file_q}|": {
            "nextPageToken": "dp-2",
            "files": [
                {
                    "id": "f1",
                    "name": "Refund_Policy.pdf",
                    "mimeType": "application/pdf",
                    "modifiedTime": "2026-01-01T00:00:00Z",
                    "size": "1200",
                    "parents": ["fid-pol"],
                },
                {
                    "id": "f2",
                    "name": "Refund_Policy_2024.pdf",
                    "mimeType": "application/pdf",
                    "modifiedTime": "2025-01-01T00:00:00Z",
                    "size": "1000",
                    "parents": ["fid-arc"],
                },
            ],
        },
        f"{file_q}|dp-2": {
            "files": [
                {
                    "id": "f3",
                    "name": "Leadership_Compensation.txt",
                    "mimeType": "text/plain",
                    "modifiedTime": "2026-02-01T00:00:00Z",
                    "size": "300",
                    "parents": ["fid-res"],
                },
                {
                    "id": "f4",
                    "name": "Root_Notes.txt",
                    "mimeType": "text/plain",
                    "modifiedTime": "2026-02-02T00:00:00Z",
                    "size": "150",
                    "parents": ["unknown-root"],
                },
            ]
        },
    }

    fake_service = _make_fake_drive_service(pages)
    connector = GoogleDriveConnector(
        credentials=MagicMock(),
        folder_id="",
        max_files=10,
        service_factory=lambda: fake_service,
    )
    files = connector.list_files()
    assert [(f.folder, f.file_name, f.doc_id) for f in files] == [
        ("", "Root_Notes.txt", "f4"),
        ("Archive", "Refund_Policy_2024.pdf", "f2"),
        ("Policies", "Refund_Policy.pdf", "f1"),
        ("Restricted", "Leadership_Compensation.txt", "f3"),
    ]

    # Verify max_files cap stops pagination cleanly
    capped_service = _make_fake_drive_service(pages)
    capped_connector = GoogleDriveConnector(
        credentials=MagicMock(),
        folder_id="",
        max_files=2,
        service_factory=lambda: capped_service,
    )
    capped_files = capped_connector.list_files()
    assert len(capped_files) == 2
    assert [(f.folder, f.file_name) for f in capped_files] == [
        ("Archive", "Refund_Policy_2024.pdf"),
        ("Policies", "Refund_Policy.pdf"),
    ]
