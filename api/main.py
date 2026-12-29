import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from api import config as C
from connectors.gdrive import (
    build_oauth_flow,
    get_connector,
    load_oauth_credentials,
    resolve_auth_mode,
    save_oauth_credentials,
)
from connectors.state import StateStore
from connectors.sync_engine import SyncEngine
from embedding.client import LLMServiceError
from search.cache import RAGCache
from search.opensearch_store import BaseVectorStore, get_vector_store
from search.rag import RAGEngine

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
_OAUTH_STATE_TTL_SECONDS = 600.0


@dataclass
class RuntimeContainer:
    state_store: StateStore
    vector_store: BaseVectorStore
    cache: RAGCache
    rag_engine: RAGEngine
    sync_engine: Optional[SyncEngine] = None


def get_runtime(fastapi_app: FastAPI) -> RuntimeContainer:
    rt: Optional[RuntimeContainer] = getattr(fastapi_app.state, "runtime", None)
    if rt is None:
        state_store = StateStore(C.STATE_DB_PATH)
        vector_store = get_vector_store()
        cache = RAGCache(max_size=C.CACHE_MAX_SIZE)
        rag_engine = RAGEngine(
            state_store=state_store,
            vector_store=vector_store,
            cache=cache,
        )
        rt = RuntimeContainer(
            state_store=state_store,
            vector_store=vector_store,
            cache=cache,
            rag_engine=rag_engine,
            sync_engine=None,
        )
        fastapi_app.state.runtime = rt
    return rt


def _ensure_sync_engine(rt: RuntimeContainer) -> SyncEngine:
    if rt.sync_engine is None:
        connector = get_connector()
        rt.sync_engine = SyncEngine(
            connector=connector,
            state_store=rt.state_store,
            vector_store=rt.vector_store,
        )
    return rt.sync_engine


def _get_oauth_states(fastapi_app: FastAPI) -> Dict[str, Dict[str, Any]]:
    states: Optional[Dict[str, Dict[str, Any]]] = getattr(
        fastapi_app.state, "oauth_states", None
    )
    if states is None:
        states = {}
        fastapi_app.state.oauth_states = states
    now = time.time()
    expired = [
        k
        for k, entry in states.items()
        if not isinstance(entry, dict)
        or now - float(entry.get("created_at", 0.0)) > _OAUTH_STATE_TTL_SECONDS
    ]
    for k in expired:
        states.pop(k, None)
    return states


def _reset_sync_engine(fastapi_app: FastAPI) -> None:
    rt: Optional[RuntimeContainer] = getattr(fastapi_app.state, "runtime", None)
    if rt is not None:
        rt.sync_engine = None


class AskRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    folder: Optional[str] = None
    folders: Optional[List[str]] = None
    exclude_folders: Optional[List[str]] = None
    file_name: Optional[str] = None
    mime_type: Optional[str] = None
    doc_id: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if len(cleaned) < 2:
            raise ValueError("query must be at least 2 characters long")
        if len(cleaned) > 1000:
            raise ValueError("query must be at most 1000 characters long")
        return cleaned

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and (value < 1 or value > 20):
            raise ValueError("top_k must be between 1 and 20")
        return value

    def merged_filters(self) -> Dict[str, Any]:
        merged: Dict[str, Any] = dict(self.filters) if self.filters else {}
        for key in (
            "folder",
            "folders",
            "exclude_folders",
            "file_name",
            "mime_type",
            "doc_id",
        ):
            val = getattr(self, key)
            if val is not None:
                merged[key] = val
        return merged


app = FastAPI(title="Highwatch AI — RAG + Google Drive Platform")
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return FileResponse(str(index_path))


@app.get("/health")
def health() -> Dict[str, Any]:
    rt = get_runtime(app)
    return {
        "status": "ok",
        "sync_version": rt.state_store.get_sync_version(),
        "indexed_chunks": rt.vector_store.count(),
        "vector_store": rt.vector_store.health(),
        "cache": rt.cache.stats(),
        "fake_models": C.FAKE_MODELS,
    }


@app.get("/auth/google/status")
def auth_google_status() -> Dict[str, Any]:
    local_mode = bool(C.LOCAL_DRIVE_DIR)
    oauth_client_configured = bool(
        C.GDRIVE_OAUTH_CLIENT_FILE and os.path.isfile(C.GDRIVE_OAUTH_CLIENT_FILE)
    )
    sa_configured = bool(
        C.GDRIVE_SERVICE_ACCOUNT_FILE and os.path.isfile(C.GDRIVE_SERVICE_ACCOUNT_FILE)
    )
    auth_mode = resolve_auth_mode()
    if local_mode:
        connected = True
    elif auth_mode == "oauth":
        connected = load_oauth_credentials(C.GDRIVE_TOKEN_FILE) is not None
    elif auth_mode == "service_account":
        connected = sa_configured
    else:
        connected = False

    folder_scope = C.GDRIVE_FOLDER_ID if C.GDRIVE_FOLDER_ID else "entire_drive"
    return {
        "local_mode": local_mode,
        "auth_mode": auth_mode,
        "connected": connected,
        "oauth_client_configured": oauth_client_configured,
        "service_account_configured": sa_configured,
        "folder_scope": folder_scope,
    }


@app.get("/auth/google/login")
def auth_google_login() -> RedirectResponse:
    if not C.GDRIVE_OAUTH_CLIENT_FILE or not os.path.isfile(C.GDRIVE_OAUTH_CLIENT_FILE):
        raise HTTPException(
            status_code=400,
            detail=(
                "Missing OAuth client file at credentials/oauth_client.json. "
                "Download it from Google Cloud Console first."
            ),
        )
    state = secrets.token_urlsafe(24)
    flow = build_oauth_flow(
        C.GDRIVE_OAUTH_CLIENT_FILE,
        C.OAUTH_REDIRECT_URI,
        state=state,
    )
    auth_url, _ = flow.authorization_url(
        access_type="offline",
        prompt="consent",
    )
    # Persist PKCE code_verifier generated during authorization_url().
    _get_oauth_states(app)[state] = {
        "created_at": time.time(),
        "code_verifier": getattr(flow, "code_verifier", None),
    }
    return RedirectResponse(url=auth_url, status_code=302)


@app.get("/auth/google/callback")
def auth_google_callback(
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
) -> RedirectResponse:
    if error:
        return RedirectResponse(
            url=f"/?auth_error={quote(error, safe='')}", status_code=302
        )

    states = _get_oauth_states(app)
    entry = states.pop(state, None) if state else None
    if (
        not isinstance(entry, dict)
        or time.time() - float(entry.get("created_at", 0.0)) > _OAUTH_STATE_TTL_SECONDS
    ):
        raise HTTPException(status_code=400, detail="Invalid or expired OAuth state.")

    if not code:
        raise HTTPException(status_code=400, detail="Missing OAuth authorization code.")
    if not C.GDRIVE_OAUTH_CLIENT_FILE or not os.path.isfile(C.GDRIVE_OAUTH_CLIENT_FILE):
        raise HTTPException(
            status_code=400,
            detail="Missing OAuth client file at credentials/oauth_client.json.",
        )

    try:
        os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
        flow = build_oauth_flow(
            C.GDRIVE_OAUTH_CLIENT_FILE,
            C.OAUTH_REDIRECT_URI,
            state=state,
        )
        flow.code_verifier = entry.get("code_verifier")
        # Pass code directly so http://localhost works without InsecureTransportError.
        flow.fetch_token(code=code)
        granted_scopes = flow.credentials.scopes
        if granted_scopes and "https://www.googleapis.com/auth/drive.readonly" not in granted_scopes:
            return RedirectResponse(
                url=(
                    "/?auth_error="
                    + quote("Google Drive read-only permission was not granted.", safe="")
                ),
                status_code=302,
            )
        save_oauth_credentials(flow.credentials, C.GDRIVE_TOKEN_FILE)
    except Exception as exc:
        return RedirectResponse(
            url=f"/?auth_error={quote(str(exc), safe='')}", status_code=302
        )

    _reset_sync_engine(app)
    return RedirectResponse(url="/?auth=connected", status_code=302)


@app.post("/auth/google/disconnect")
def auth_google_disconnect() -> Dict[str, Any]:
    if C.GDRIVE_TOKEN_FILE and os.path.isfile(C.GDRIVE_TOKEN_FILE):
        os.unlink(C.GDRIVE_TOKEN_FILE)
    _reset_sync_engine(app)
    return {"connected": False, "message": "Google Drive disconnected."}


@app.post("/sync-drive")
async def sync_drive(wait: bool = False) -> JSONResponse:
    rt = get_runtime(app)
    try:
        engine = _ensure_sync_engine(rt)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if wait:
        job = await engine.run_sync_and_wait()
        return JSONResponse(
            status_code=200,
            content={
                "job_id": job["job_id"],
                "status": job["status"],
                "already_running": False,
                "job": job,
            },
        )

    job, already_running = await engine.trigger_sync()
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job["job_id"],
            "status": job["status"],
            "already_running": already_running,
            "job": job,
        },
    )


@app.get("/sync-status/latest")
def sync_status_latest() -> Dict[str, Any]:
    rt = get_runtime(app)
    return {
        "job": rt.state_store.get_latest_job(),
        "sync_version": rt.state_store.get_sync_version(),
    }


@app.get("/sync-status/{job_id}")
def sync_status(job_id: str) -> Dict[str, Any]:
    rt = get_runtime(app)
    job = rt.state_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown sync job: {job_id}")
    return job


@app.get("/documents")
def documents(status: Optional[str] = None) -> Dict[str, Any]:
    rt = get_runtime(app)
    return {
        "documents": rt.state_store.list_documents(status=status),
        "sync_version": rt.state_store.get_sync_version(),
        "total_chunks": rt.vector_store.count(),
    }


@app.post("/ask")
def ask(body: AskRequest) -> Dict[str, Any]:
    rt = get_runtime(app)
    try:
        return rt.rag_engine.ask(
            query=body.query,
            filters=body.merged_filters(),
            top_k=body.top_k,
        )
    except LLMServiceError as exc:
        raise HTTPException(status_code=503, detail=f"LLM service unavailable: {exc}")
