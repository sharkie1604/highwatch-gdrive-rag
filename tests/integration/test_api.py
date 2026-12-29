from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from api import config as C
from api import main
from connectors.gdrive import LocalDriveConnector
from connectors.state import StateStore
from connectors.sync_engine import SyncEngine
from embedding.client import LLMServiceError
from search.cache import RAGCache
from search.opensearch_store import InMemoryVectorStore
from search.rag import REFUSAL_TEXT, RAGEngine


@pytest.fixture(autouse=True)
def _reset_runtime() -> Iterator[None]:
    prev = getattr(main.app.state, "runtime", None)
    main.app.state.runtime = None
    yield
    cur = getattr(main.app.state, "runtime", None)
    if cur is not None and cur is not prev:
        cur.state_store.close()
    main.app.state.runtime = None


def _build_runtime(tmp_path: Path, drive_dir: Path) -> main.RuntimeContainer:
    state = StateStore(str(tmp_path / "state.db"))
    vstore = InMemoryVectorStore(dim=C.EMBED_DIM)
    cache = RAGCache(max_size=16)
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


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/sync-status/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Sync job {job_id} did not finish within {timeout}s")


def test_dashboard_health_and_error_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "USE_MEMORY_STORE", True)
    # Hash-based fake embeddings produce lower raw cosine values than nomic-embed-text.
    monkeypatch.setattr(C, "MIN_SCORE", 0.25)
    monkeypatch.setattr(C, "STATE_DB_PATH", str(tmp_path / "empty.db"))
    monkeypatch.setattr(C, "LOCAL_DRIVE_DIR", "")
    monkeypatch.setattr(C, "GDRIVE_AUTH_MODE", "auto")
    monkeypatch.setattr(C, "GDRIVE_OAUTH_CLIENT_FILE", str(tmp_path / "missing_oauth.json"))
    monkeypatch.setattr(C, "GDRIVE_TOKEN_FILE", str(tmp_path / "missing_token.json"))
    monkeypatch.setattr(C, "GDRIVE_SERVICE_ACCOUNT_FILE", str(tmp_path / "missing.json"))
    monkeypatch.setattr(C, "GDRIVE_FOLDER_ID", "")

    with TestClient(main.app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "text/html" in r_idx.headers["content-type"]
        assert "Highwatch AI" in r_idx.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        health_body = r_health.json()
        assert health_body["status"] == "ok"
        assert health_body["sync_version"] == 0
        assert health_body["indexed_chunks"] == 0
        assert health_body["fake_models"] is True

        # Empty/whitespace query -> 422
        assert client.post("/ask", json={"query": "   "}).status_code == 422
        assert client.post("/ask", json={"query": "a"}).status_code == 422
        assert client.post("/ask", json={"query": "valid?", "top_k": 99}).status_code == 422

        # Unknown job id -> 404
        assert client.get("/sync-status/nonexistent").status_code == 404

        # Missing Drive config -> 400
        r_sync = client.post("/sync-drive")
        assert r_sync.status_code == 400

        # Empty index ask returns grounded refusal without crashing
        r_empty_ask = client.post("/ask", json={"query": "What is our refund policy?"})
        assert r_empty_ask.status_code == 200
        empty_body = r_empty_ask.json()
        assert empty_body["grounded"] is False
        assert empty_body["answer"] == REFUSAL_TEXT


def test_sync_ask_caching_filters_and_invalidation_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_upload = Path("sample_data/nimbus_sample_data/drive_upload")
    sample_updated_refund = Path(
        "sample_data/nimbus_sample_data/sync_changes/Refund_Policy.pdf"
    )
    if not sample_upload.is_dir() or not sample_updated_refund.is_file():
        pytest.skip("sample_data/nimbus_sample_data not present")

    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "USE_MEMORY_STORE", True)
    # Hash-based fake embeddings produce lower raw cosine values than nomic-embed-text.
    monkeypatch.setattr(C, "MIN_SCORE", 0.25)

    drive_dir = tmp_path / "drive"
    shutil.copytree(sample_upload, drive_dir)
    rt = _build_runtime(tmp_path, drive_dir)

    with TestClient(main.app) as client:
        # Async POST /sync-drive (202) + polling + /sync-status/latest
        r_sync = client.post("/sync-drive")
        assert r_sync.status_code == 202
        sync_body = r_sync.json()
        job_id = sync_body["job_id"]
        assert sync_body["already_running"] is False

        final_job = _wait_for_job(client, job_id)
        assert final_job["status"] == "completed"
        assert final_job["added"] == 10
        assert final_job["skipped"] == 6

        r_latest = client.get("/sync-status/latest")
        assert r_latest.status_code == 200
        assert r_latest.json()["job"]["job_id"] == job_id
        assert r_latest.json()["sync_version"] == 1

        # GET /documents includes indexed + duplicate + error + skipped
        r_docs = client.get("/documents")
        assert r_docs.status_code == 200
        docs_payload = r_docs.json()
        assert len(docs_payload["documents"]) == 16
        statuses = {d["status"] for d in docs_payload["documents"]}
        assert {"indexed", "duplicate", "error", "skipped"} <= statuses

        # POST /ask happy path (fresh)
        r_ask1 = client.post(
            "/ask",
            json={"query": "What is our refund policy?", "folder": "Policies"},
        )
        assert r_ask1.status_code == 200
        ans1 = r_ask1.json()
        assert ans1["grounded"] is True
        assert ans1["cached"] is False
        assert ans1["sync_version"] == 1
        assert "Policies/Refund_Policy.pdf" in ans1["sources"]
        assert "14 days" in ans1["answer"]

        # Repeat identical query -> Tier-2 cache hit (normalized filter parity too)
        r_ask2 = client.post(
            "/ask",
            json={
                "query": "  what is our   refund policy? ",
                "folder": "Policies",
                "exclude_folders": [],
            },
        )
        assert r_ask2.status_code == 200
        ans2 = r_ask2.json()
        assert ans2["cached"] is True
        assert ans2["answer"] == ans1["answer"]
        assert ans2["sources"] == ans1["sources"]
        assert rt.cache.stats()["answer_hits"] == 1

        # Metadata filtering: exclude Archive & Restricted hides Leadership_Compensation.txt
        r_restricted = client.post(
            "/ask",
            json={
                "query": "What is leadership compensation?",
                "exclude_folders": ["Archive", "Restricted"],
            },
        )
        assert r_restricted.status_code == 200
        restricted_body = r_restricted.json()
        assert all(
            not s.startswith("Restricted/") and not s.startswith("Archive/")
            for s in restricted_body["sources"]
        )

        # Verify Restricted IS reachable when not excluded
        r_restricted_allowed = client.post(
            "/ask",
            json={
                "query": "What is leadership compensation?",
                "folder": "Restricted",
            },
        )
        assert r_restricted_allowed.status_code == 200
        allowed_body = r_restricted_allowed.json()
        assert allowed_body["grounded"] is True
        assert "Restricted/Leadership_Compensation.txt" in allowed_body["sources"]

        # Incremental sync with updated Refund_Policy.pdf invalidates Tier-2 cache
        target_refund = drive_dir / "Policies" / "Refund_Policy.pdf"
        old_mtime = target_refund.stat().st_mtime
        shutil.copyfile(sample_updated_refund, target_refund)
        os.utime(target_refund, (old_mtime + 5.0, old_mtime + 5.0))

        r_wait = client.post("/sync-drive?wait=true")
        assert r_wait.status_code == 200
        wait_body = r_wait.json()
        assert wait_body["job"]["updated"] == 1
        assert wait_body["job"]["status"] == "completed"
        assert rt.state_store.get_sync_version() == 2

        # Same query now misses Tier-2 cache, returns bumped sync_version and new text
        r_ask3 = client.post(
            "/ask",
            json={"query": "What is our refund policy?", "folder": "Policies"},
        )
        assert r_ask3.status_code == 200
        ans3 = r_ask3.json()
        assert ans3["cached"] is False
        assert ans3["sync_version"] == 2
        assert ans3["grounded"] is True
        assert "10 days" in ans3["answer"] or "Version 3.0" in ans3["answer"]
        assert "14 days" not in ans3["answer"]
        # Tier-1 embedding cache survived the sync!
        assert rt.cache.stats()["embed_hits"] >= 1


def test_ask_returns_503_on_llm_service_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    monkeypatch.setattr(C, "USE_MEMORY_STORE", True)
    # Hash-based fake embeddings produce lower raw cosine values than nomic-embed-text.
    monkeypatch.setattr(C, "MIN_SCORE", 0.25)

    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    (drive_dir / "note.txt").write_text(
        "Refund policy states customers receive refunds within 14 days.",
        encoding="utf-8",
    )
    rt = _build_runtime(tmp_path, drive_dir)

    def failing_chat(system_prompt: str, user_prompt: str) -> str:
        raise LLMServiceError("Ollama daemon unreachable")

    rt.rag_engine.chat_fn = failing_chat

    with TestClient(main.app) as client:
        assert client.post("/sync-drive?wait=true").status_code == 200
        res = client.post("/ask", json={"query": "refund policy days"})
        assert res.status_code == 503
        assert "LLM service unavailable" in res.json()["detail"]


def test_rag_cache_lru_and_model_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(C, "FAKE_MODELS", True)
    cache = RAGCache(max_size=2)
    state = StateStore(str(tmp_path / "refusal.db"))
    vstore = InMemoryVectorStore(dim=C.EMBED_DIM)
    try:
        from embedding.client import embed_documents

        chunks = [
            {
                "chunk_id": "d1::chunk_0000",
                "chunk_index": 0,
                "doc_id": "d1",
                "file_name": "Policy.txt",
                "folder": "Policies",
                "text": "Refund policy allows refund requests within 14 days.",
            }
        ]
        vstore.upsert_chunks(chunks, embed_documents([chunks[0]["text"]]))
        state.bump_sync_version()

        rag = RAGEngine(
            state_store=state,
            vector_store=vstore,
            cache=cache,
            chat_fn=lambda sys_p, usr_p: REFUSAL_TEXT,
        )
        ans = rag.ask("refund policy 14 days")
        assert ans["grounded"] is False
        assert ans["sources"] == []
        assert ans["citations"] == []
        assert ans["answer"] == REFUSAL_TEXT

        # Verify LRU eviction at max_size=2
        import numpy as np

        cache.set_embedding("q1", np.ones(4, dtype=np.float32))
        cache.set_embedding("q2", np.ones(4, dtype=np.float32))
        assert cache.get_embedding("q1") is not None  # refreshes q1
        cache.set_embedding("q3", np.ones(4, dtype=np.float32))  # evicts q2
        assert cache.get_embedding("q2") is None
        assert cache.get_embedding("q1") is not None
        assert cache.get_embedding("q3") is not None
    finally:
        state.close()


def test_oauth_status_login_callback_and_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import stat
    from unittest.mock import MagicMock
    from urllib.parse import parse_qs, urlparse

    client_file = tmp_path / "oauth_client.json"
    token_file = tmp_path / "data" / "gdrive_token.json"
    missing_sa = tmp_path / "missing_sa.json"

    monkeypatch.setattr(C, "LOCAL_DRIVE_DIR", "")
    monkeypatch.setattr(C, "GDRIVE_AUTH_MODE", "auto")
    monkeypatch.setattr(C, "GDRIVE_OAUTH_CLIENT_FILE", str(client_file))
    monkeypatch.setattr(C, "GDRIVE_TOKEN_FILE", str(token_file))
    monkeypatch.setattr(C, "GDRIVE_SERVICE_ACCOUNT_FILE", str(missing_sa))
    monkeypatch.setattr(C, "GDRIVE_FOLDER_ID", "")
    monkeypatch.setattr(C, "USE_MEMORY_STORE", True)
    monkeypatch.setattr(C, "STATE_DB_PATH", str(tmp_path / "oauth_state.db"))

    # Clear leftover CSRF states
    main.app.state.oauth_states = {}

    with TestClient(main.app) as client:
        # Unconfigured status & 400 when oauth_client.json is missing
        r_status0 = client.get("/auth/google/status")
        assert r_status0.status_code == 200
        assert r_status0.json() == {
            "local_mode": False,
            "auth_mode": "unconfigured",
            "connected": False,
            "oauth_client_configured": False,
            "service_account_configured": False,
            "folder_scope": "entire_drive",
        }
        assert client.get("/auth/google/login", follow_redirects=False).status_code == 400

        # Create dummy oauth_client.json and mock Google OAuth Flow
        client_file.write_text(json.dumps({"installed": {"client_id": "cid"}}), encoding="utf-8")

        fake_creds = MagicMock()
        fake_creds.scopes = [
            "https://www.googleapis.com/auth/drive.readonly",
            "openid",
        ]
        fake_creds.to_json.return_value = json.dumps(
            {
                "token": "fake-access-token",
                "refresh_token": "fake-refresh-token",
                "client_id": "cid",
                "client_secret": "csecret",
                "token_uri": "https://oauth2.googleapis.com/token",
                "scopes": ["https://www.googleapis.com/auth/drive.readonly", "openid"],
                "expiry": "2099-01-01T00:00:00Z",
            }
        )

        captured_verifiers: list = []

        def fake_build_flow(cf: str, redirect_uri: str, state: str = None) -> MagicMock:
            fl = MagicMock()
            fl.code_verifier = None

            def fake_auth_url(**kwargs: object) -> tuple:
                assert "include_granted_scopes" not in kwargs
                fl.code_verifier = "pkce-verifier-xyz"
                return (
                    f"https://accounts.google.com/o/oauth2/auth?state={state}",
                    state,
                )

            def fake_fetch_token(code: str = None) -> None:
                import os

                assert os.environ.get("OAUTHLIB_RELAX_TOKEN_SCOPE") == "1"
                captured_verifiers.append((code, fl.code_verifier))

            fl.authorization_url.side_effect = fake_auth_url
            fl.fetch_token.side_effect = fake_fetch_token
            fl.credentials = fake_creds
            return fl

        monkeypatch.setattr(main, "build_oauth_flow", fake_build_flow)

        # Status now sees oauth client configured (still disconnected)
        r_status1 = client.get("/auth/google/status")
        assert r_status1.status_code == 200
        assert r_status1.json()["auth_mode"] == "oauth"
        assert r_status1.json()["oauth_client_configured"] is True
        assert r_status1.json()["connected"] is False

        # Login redirects to Google with CSRF state and saves PKCE code_verifier
        r_login = client.get("/auth/google/login", follow_redirects=False)
        assert r_login.status_code == 302
        auth_loc = r_login.headers["location"]
        assert auth_loc.startswith("https://accounts.google.com/")
        issued_state = parse_qs(urlparse(auth_loc).query)["state"][0]
        assert issued_state in main.app.state.oauth_states
        assert main.app.state.oauth_states[issued_state]["code_verifier"] == "pkce-verifier-xyz"

        # Callback rejects invalid CSRF state
        r_bad = client.get(
            "/auth/google/callback?code=abc&state=wrong-state",
            follow_redirects=False,
        )
        assert r_bad.status_code == 400

        # Callback handles user denial cleanly
        r_denied = client.get(
            "/auth/google/callback?error=access_denied",
            follow_redirects=False,
        )
        assert r_denied.status_code == 302
        assert r_denied.headers["location"] == "/?auth_error=access_denied"

        # Valid callback restores PKCE code_verifier, saves token (0o600), and redirects
        r_cb = client.get(
            f"/auth/google/callback?code=valid-code&state={issued_state}",
            follow_redirects=False,
        )
        assert r_cb.status_code == 302
        assert r_cb.headers["location"] == "/?auth=connected"
        assert captured_verifiers == [("valid-code", "pkce-verifier-xyz")]
        assert token_file.is_file()
        file_mode = stat.S_IMODE(token_file.stat().st_mode)
        assert file_mode == 0o600
        assert issued_state not in main.app.state.oauth_states

        # Status reports connected via OAuth
        r_status2 = client.get("/auth/google/status")
        assert r_status2.status_code == 200
        assert r_status2.json()["connected"] is True
        assert r_status2.json()["auth_mode"] == "oauth"

        # Disconnect deletes token file and resets status
        r_disc = client.post("/auth/google/disconnect")
        assert r_disc.status_code == 200
        assert r_disc.json()["connected"] is False
        assert not token_file.exists()

        r_status3 = client.get("/auth/google/status")
        assert r_status3.status_code == 200
        assert r_status3.json()["connected"] is False

