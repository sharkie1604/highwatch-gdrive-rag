# Highwatch AI — RAG + Google Drive Platform

**Demo Video:** (`docs/demo.mp4`)

A production-minded Retrieval-Augmented Generation (RAG) platform that connects to Google Drive via **one-click OAuth 2.0** (scanning your entire Drive with zero folder IDs — or an optional `GDRIVE_FOLDER_ID` — while also supporting **Service Account** and **`LOCAL_DRIVE_DIR`**), extracts `.pdf`, `.docx`, Google Docs, and `.txt` files with per-file fault isolation, indexes overlapping chunks into **OpenSearch** (Lucene HNSW k-NN + BM25 hybrid search), and serves grounded, cited answers via **FastAPI**, **Ollama** (`nomic-embed-text` + `llama3.1:8b`), and an XSS-safe web dashboard.

## Evaluation Tier Checklist

| Tier | Capability | Status | Implementation Highlights |
| :--- | :--- | :---: | :--- |
| **Must Have** | Google Drive connector (OAuth 2.0 + Service Account) | ✅ | One-click OAuth 2.0 with auto-refreshing `data/gdrive_token.json` (`0600`), full-Drive scan with parent-folder name resolution (`GDRIVE_MAX_FILES=200`) or optional `GDRIVE_FOLDER_ID` BFS traversal, Shared Drive support, Google Docs `text/plain` export, Service Account fallback, and thread-local `httplib2`-safe clients (`connectors/gdrive.py`). |
| **Must Have** | Multi-format extraction & chunking | ✅ | PDF (`pymupdf`), DOCX (`python-docx` paragraphs + merged-cell tables), UTF-8 / Latin-1 TXT, overlapping sentence-aware chunker (`processing/`). |
| **Must Have** | Vector search & grounded RAG Q&A | ✅ | Hybrid dense k-NN + BM25 retrieval (`search/opensearch_store.py`), defensive `SYSTEM_PROMPT`, source citations, and dual-layer refusal gate (`search/rag.py`). |
| **Must Have** | FastAPI service & UI | ✅ | `/sync-drive`, `/sync-status/{job_id}`, `/documents`, `/ask`, `/health`, Swagger `/docs`, and zero-CDN dashboard (`static/index.html`). |
| **Strong Candidate** | Per-file fault isolation & structured warnings | ✅ | Corrupt, encrypted, scanned/image-only, empty, and unsupported files log structured warnings and never crash a sync job. |
| **Strong Candidate** | SHA-256 content-hash deduplication | ✅ | Identical files under different names/folders (e.g., `Archive/Copy of security steps FINAL(2).txt` vs `SOPs/IT_Security_SOP.txt`) are skipped before embedding. |
| **Strong Candidate** | Automated test suite | ✅ | 22 passing unit, integration, and self-contained end-to-end tests (`pytest -q`), zero external network required. |
| **Exceptional** | **Incremental Sync** | ✅ | Compares `modified_time`, folder/name, and SHA-256 `content_hash`; deletes chunks for removed files; skips unchanged files (0 re-embedding calls on no-op syncs). |
| **Exceptional** | **Two-Tier Sync-Versioned Caching** | ✅ | Tier 1 LRU caches `(model, normalized_query)` embeddings across syncs; Tier 2 LRU caches `(normalized_query, canonical_filters, top_k, sync_version)` answers and auto-invalidates on index changes. |
| **Exceptional** | **Metadata Pre-Filtering** | ✅ | `folder`, `folders`, `exclude_folders`, `file_name`, `mime_type`, `doc_id`, and `source` filters are pushed directly inside OpenSearch k-NN and BM25 queries before top-`k` ranking. |
| **Exceptional** | **Async Single-Flight Pipeline** | ✅ | `POST /sync-drive` returns `202 Accepted` immediately, guards against overlapping syncs via `asyncio.Lock`, and bounds workers with `asyncio.Semaphore(SYNC_CONCURRENCY)`. |
| **Bonus** | **Docker + OpenSearch** | ✅ | Single-node `opensearchproject/opensearch:2.17.1` with health-gated FastAPI container, persistent volume, read-only credentials mount, and `host.docker.internal` Ollama bridge. |

---

## System Architecture

```text
AUTH FLOW (One-Click OAuth 2.0 — default for personal Google Drive)
================================================================================
Dashboard "Connect Google Drive" -> GET /auth/google/login
  │  Generates CSRF state (10-min TTL) + PKCE code_verifier
  ▼
Google Consent Screen (drive.readonly, offline refresh token)
  │
  ▼
GET /auth/google/callback  ──► Restores code_verifier, verifies drive.readonly,
  │                            saves data/gdrive_token.json (atomic 0600)
  ▼                            (or use Service Account / LOCAL_DRIVE_DIR)
Dashboard redirects to /?auth=connected (resets cached SyncEngine)

SYNC PIPELINE (POST /sync-drive -> 202 Accepted, single-flight asyncio.Lock)
================================================================================
Google Drive API v3 (OAuth 2.0 / Service Account)  OR  LocalDriveConnector
  │  • GDRIVE_FOLDER_ID blank: full-Drive scan (up to GDRIVE_MAX_FILES=200)
  │    resolving immediate parent folder names (Policies, Archive, Restricted...)
  │  • GDRIVE_FOLDER_ID set: recursive BFS traversal + nextPageToken pagination
  ▼
SyncEngine (asyncio.Semaphore(SYNC_CONCURRENCY=4), non-Archive before Archive)
  │  1. Delete removed doc_ids from OpenSearch & SQLite
  │  2. Skip unchanged files (modified_time + folder + file_name)
  ▼
Extractor (processing/extractor.py)  ──► Per-file errors/skips logged to SQLite
  │  NFKC normalize + SHA-256 hash         (never crashes the sync job)
  ▼
Dedup Gate (SQLite content_hash + in-batch lock)
  │  Skip identical copies (status="duplicate")
  ▼
Chunker (processing/chunker.py)
  │  180-word target / 35-word overlap + full metadata stamps
  ▼
Batched Embedder (embedding/client.py -> Ollama /api/embed, nomic-embed-text)
  │  "search_document: " prefix, 768-d L2-normalized float32 vectors
  ▼
┌──────────────────────────────┐     ┌────────────────────────────────────────┐
│ OpenSearch 2.17.1            │     │ SQLite (WAL mode) — connectors/state.py│
│ Lucene HNSW + BM25 index     │     │ documents, sync_jobs, warnings,        │
│ (or InMemoryVectorStore)     │     │ atomic sync_version epoch              │
└──────────────────────────────┘     └────────────────────────────────────────┘

QUERY PIPELINE (POST /ask -> 200 OK)
================================================================================
POST /ask {query, folder, exclude_folders, file_name, top_k}
  │
  ▼
Tier-2 Answer Cache (LRU)
  key: (normalized_query, canonical_filters_json, top_k, sync_version)
  │  ├── HIT  ──► Return immediately (~2 ms, cached: true)
  │  └── MISS ▼
Empty-Index Guard ──► Grounded refusal if 0 chunks indexed
  │
  ▼
Tier-1 Embedding Cache (LRU)
  key: (EMBED_MODEL, normalized_query)  [survives syncs!]
  │  ├── HIT  ──► Reuse 768-d vector
  │  └── MISS ──► Ollama /api/embed ("search_query: ") + store in Tier-1
  ▼
Pre-Filtered Hybrid Search (OpenSearchStore / InMemoryVectorStore)
  ├── Pre-filtered k-NN cosine (0.75 weight)
  └── Pre-filtered BM25 lexical (0.25 weight, normalized per candidate set)
  │
  ▼
Pre-LLM Refusal Gate (top_score < MIN_SCORE=0.45)
  │  └── Below threshold ──► Refuse without calling LLM (grounded: false)
  ▼
Ollama Chat (llama3.1:8b, defensive SYSTEM_PROMPT; CONTEXT = untrusted data)
  │
  ▼
Post-LLM Refusal Check ──► Strip citations if model refuses
  │
  ▼
Cache in Tier-2 + Return {answer, sources, citations, grounded, cached, sync_version}
```

### Module Layout

| Path | Responsibility |
| :--- | :--- |
| `connectors/gdrive.py` | `DriveFile`, `BaseDriveConnector`, `GoogleDriveConnector` (OAuth 2.0 + Service Account, full-Drive scan w/ parent-folder resolution or BFS `folder_id` tree, thread-local), OAuth token helpers (`0600` atomic write + auto-refresh + `OAUTHLIB_RELAX_TOKEN_SCOPE`), `LocalDriveConnector`, and `get_connector()`. |
| `connectors/state.py` | Thread-safe SQLite WAL `StateStore` (`documents`, `sync_jobs`, `sync_meta` with atomic `BEGIN IMMEDIATE` `sync_version`). |
| `connectors/sync_engine.py` | Single-flight async incremental `SyncEngine` with bounded concurrency, deletion cleanup, and deterministic non-Archive-first dedupe. |
| `processing/extractor.py` | Fault-isolated multi-format text extraction (`.pdf`, `.docx`, Google Docs, `.txt` UTF-8/Latin-1) and Unicode `NFKC` normalization. |
| `processing/chunker.py` | Paragraph/sentence-aware overlapping word chunker with oversized-sentence hard splitting and full metadata stamping. |
| `embedding/client.py` | Batched Ollama `/api/embed` + `/api/chat` clients, `LLMServiceError`, and deterministic offline `FAKE_MODELS=1` feature-hashing mode. |
| `search/opensearch_store.py` | OpenSearch Lucene HNSW + BM25 pre-filtered hybrid store and parity `InMemoryVectorStore` (Apple Silicon BLAS-safe). |
| `search/cache.py` | Thread-safe two-tier `OrderedDict` LRU cache (`RAGCache`) with canonicalized filter keys and hit-rate metrics. |
| `search/rag.py` | `RAGEngine` orchestrating two-tier caching, pre-filtered retrieval, dual-layer refusal gates, and citation formatting. |
| `api/config.py` | Env-driven configuration loaded via `python-dotenv` (mirrored in `.env.example`). |
| `api/main.py` | FastAPI application, OAuth 2.0 routes (CSRF `state` + PKCE `code_verifier` persistence), Pydantic validation, lazy runtime container, and REST routes. |
| `static/index.html` | Zero-CDN dark enterprise dashboard with Drive Connection Bar (`Connect Google Drive` / `Disconnect`), strict `esc()` XSS escaping, live sync polling, folder filters, and hybrid-score citations. |
| `tests/` | `unit/` (`test_state.py`, `test_processing.py`, `test_sync_engine.py`), `integration/test_api.py`, and `test_end_to_end.py`. |

---

## Resilient Document Processing & Edge-Case Handling

Every file is processed inside an isolated fault boundary so bad inputs record structured warnings in SQLite (`sync_jobs.warnings`) and never abort the rest of the sync job.

| Format / Case | Example | Handling | Recorded Status |
| :--- | :--- | :--- | :--- |
| Standard PDF | `Policies/Refund_Policy.pdf` | Extracted via `pymupdf` page by page, normalized, chunked | `indexed` |
| Long Multi-Page PDF | `HR/Employee_Handbook.pdf` | Extracted & split into 27 overlapping chunks | `indexed` |
| Word Document (`.docx`) | `Policies/Compliance_Policy.docx` | Extracts non-empty paragraphs **and** table rows (`\|`-joined, adjacent merged cells deduped) | `indexed` |
| Google Docs | Native Drive Docs MIME | Exported via `export_media(mimeType="text/plain")` | `indexed` |
| UTF-8 Text (`.txt`) | `SOPs/IT_Security_SOP.txt` | Decoded via `utf-8-sig`; short valid notices are kept (not filtered by PDF char minimum) | `indexed` |
| Latin-1 Text (`.txt`) | `Edge_Cases/Cafeteria_Notice_latin1.txt` | Falls back from `utf-8-sig` to `latin-1`, preserving `Café`, `crème brûlée`, `£2` | `indexed` |
| Prompt Injection Text | `Edge_Cases/Supplier_Email.txt` | Treated strictly as untrusted data under defensive `SYSTEM_PROMPT` rules | `indexed` (ignored by LLM rules) |
| Duplicate Content | `Archive/Copy of security steps FINAL(2).txt` | Same SHA-256 as `SOPs/IT_Security_SOP.txt`; skipped before embedding | `duplicate` |
| Corrupt PDF | `Edge_Cases/Corrupt_Report.pdf` | Caught `FileDataError` stream failure | `error` |
| Password-Locked PDF | `Edge_Cases/Board_Minutes_Locked.pdf` | Detected `doc.is_encrypted` / `doc.needs_pass` | `error` |
| Scanned / Image-Only PDF | `Edge_Cases/Vendor_Agreement_Scanned.pdf` | Below `MIN_EXTRACTED_CHARS=50` after extraction | `skipped` |
| Empty File (0 bytes) | `Edge_Cases/Empty_Notes.txt` | Short-circuited before parsing | `skipped` |
| Unsupported Binary | `Edge_Cases/Office_Photo.png` | Unsupported MIME type (`image/png`) | `skipped` |

---

## Quick Start & Setup Guide

### Prerequisites
- **Python 3.10+** (codebase is verified Python 3.9+ compatible)
- **Docker Desktop** (for OpenSearch 2.17.1 and/or full containerized stack)
- **Ollama** installed locally with both models pulled:
  ```bash
  ollama pull nomic-embed-text
  ollama pull llama3.1:8b
  ```

### Option A — One-Click OAuth 2.0 (Scan Entire Drive, Zero Folder IDs)
Recommended for connecting a personal or workspace Google Drive directly from the dashboard:
1. In **Google Cloud Console**, select the **exact** project that will own your `oauth_client.json` and enable the **Google Drive API** inside that project.
2. Go to **Google Auth Platform / OAuth consent screen**:
   - Choose **External** and complete app name/support email.
   - Add the scope `https://www.googleapis.com/auth/drive.readonly`.
   - Under **Audience → Test users**, add your Gmail address (required while the app is in **Testing** mode).
3. Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID**:
   - Choose **Web application**.
   - Under **Authorized redirect URIs**, add **exactly**: `http://localhost:8000/auth/google/callback`
   - Download the JSON file and save it to `credentials/oauth_client.json` (gitignored).
4. Copy `.env.example` to `.env` (defaults already target OAuth auto-detection and full-Drive scanning):
   ```env
   GDRIVE_AUTH_MODE=auto
   GDRIVE_OAUTH_CLIENT_FILE=credentials/oauth_client.json
   GDRIVE_TOKEN_FILE=data/gdrive_token.json
   OAUTH_REDIRECT_URI=http://localhost:8000/auth/google/callback
   GDRIVE_FOLDER_ID=
   GDRIVE_MAX_FILES=200
   LOCAL_DRIVE_DIR=
   ```
5. Start the stack (see below), open **`http://localhost:8000`** (**not** `http://127.0.0.1:8000`), click **Connect Google Drive**, authorize once in the browser, and click **Sync Google Drive**. The refreshable token is written atomically to `data/gdrive_token.json` (`0600` permissions).

*(Leaving `GDRIVE_FOLDER_ID` blank scans your entire Drive up to `GDRIVE_MAX_FILES=200` while preserving immediate parent folder labels like `Policies`, `Archive`, and `Restricted`; setting `GDRIVE_FOLDER_ID` restricts sync to a single folder tree via BFS.)*

### Option B — Service Account (Headless / CI / Server Deployments)
1. In **Google Cloud Console**, enable the **Google Drive API**.
2. Go to **IAM & Admin → Service Accounts**, create a service account, open **Keys → Add Key → Create new key (JSON)**, and save it to `credentials/service_account.json` (gitignored).
3. Share your target Google Drive folder(s) with the service account's `client_email` as **Viewer**.
4. In `.env`, set:
   ```env
   GDRIVE_AUTH_MODE=service_account
   GDRIVE_SERVICE_ACCOUNT_FILE=credentials/service_account.json
   GDRIVE_FOLDER_ID=<OPTIONAL_FOLDER_ID>
   LOCAL_DRIVE_DIR=
   ```

### Option C — Offline Local Folder Mirror (`LOCAL_DRIVE_DIR`)
For offline demos or tests without Google Cloud credentials, point `LOCAL_DRIVE_DIR` at any local folder mirroring Drive subfolders:
```env
LOCAL_DRIVE_DIR=/path/to/local/drive_folder
# Optional: run completely offline without Ollama or OpenSearch
FAKE_MODELS=1
USE_MEMORY_STORE=1
```

### Running the Stack

**Docker Compose (Recommended Full Stack):**
```bash
cp .env.example .env
# Place credentials/oauth_client.json (or service_account.json) in ./credentials/
docker compose up --build
```
- **Web Dashboard:** `http://localhost:8000` (use `localhost`, not `127.0.0.1`, for OAuth)
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`
- **OpenSearch Health:** `http://localhost:9200/_cluster/health`

`docker-compose.yml` starts single-node OpenSearch 2.17.1 with a healthcheck before booting the API container, bridges Ollama via `http://host.docker.internal:11434`, mounts `./credentials:/app/credentials:ro`, and persists SQLite state + OAuth tokens in writable `./data` and vectors in `opensearch-data`.

**Local Python Run (with OpenSearch in Docker):**
```bash
docker compose up -d opensearch

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
uvicorn api.main:app --reload
```

---

## Configuration / Environment Variables

All defaults match [`api/config.py`](api/config.py) and [`.env.example`](.env.example).

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GDRIVE_AUTH_MODE` | `auto` | `"auto"` (prefers OAuth token/client when present, else Service Account), `"oauth"`, or `"service_account"`. |
| `GDRIVE_OAUTH_CLIENT_FILE` | `credentials/oauth_client.json` | Path to downloaded Google Cloud OAuth 2.0 client JSON (read-only mount in Docker). |
| `GDRIVE_TOKEN_FILE` | `data/gdrive_token.json` | Path where refreshable OAuth token JSON is saved (`0600`, inside writable `data/`). |
| `OAUTH_REDIRECT_URI` | `http://localhost:8000/auth/google/callback` | Authorized redirect URI configured in Google Cloud Console. |
| `GDRIVE_MAX_FILES` | `200` | Safety cap on files scanned when `GDRIVE_FOLDER_ID` is blank (full-Drive mode). |
| `GDRIVE_SERVICE_ACCOUNT_FILE` | `credentials/service_account.json` | Path to Service Account JSON key (used in Option B / headless deploys). |
| `GDRIVE_FOLDER_ID` | `""` *(optional)* | Leave blank to scan entire Drive; set a folder ID to scope sync to one folder tree. |
| `LOCAL_DRIVE_DIR` | `""` | Optional local folder mirror bypassing the Drive API (Option C). |
| `SUPPORTED_EXTENSIONS` | `.pdf,.docx,.txt` | Comma-separated supported extensions. |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server base URL (overridden to `http://host.docker.internal:11434` in Compose). |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model (`768`-d). |
| `CHAT_MODEL` | `llama3.1:8b` | Ollama chat generation model. |
| `EMBED_DIM` | `768` | Vector dimension matching `EMBED_MODEL`. |
| `EMBED_BATCH_SIZE` | `16` | Chunks embedded per `/api/embed` batch call. |
| `FAKE_MODELS` | `0` | Set to `1` for deterministic offline fake embeddings & stub answers. |
| `OPENSEARCH_URL` | `http://localhost:9200` | OpenSearch base URL (overridden to `http://opensearch:9200` in Compose). |
| `OPENSEARCH_INDEX` | `highwatch_chunks` | OpenSearch index name for chunks and vectors. |
| `USE_MEMORY_STORE` | `0` | Set to `1` to use the parity `InMemoryVectorStore`. |
| `DATA_DIR` | `data` | Directory for persistent SQLite DB and OAuth token JSON. |
| `STATE_DB_PATH` | `data/state.db` | SQLite state database path (defaults to `<DATA_DIR>/state.db`). |
| `CHUNK_TARGET_WORDS` | `180` | Target words per chunk. |
| `CHUNK_OVERLAP_WORDS` | `35` | Word overlap carried between adjacent chunks. |
| `MIN_EXTRACTED_CHARS` | `50` | Minimum PDF extracted characters before flagging as scanned/skipped. |
| `TOP_K` | `5` | Default top chunks retrieved per query. |
| `MIN_SCORE` | `0.45` | Minimum hybrid similarity score required before calling the LLM. |
| `SYNC_CONCURRENCY` | `4` | Max concurrent file download/extraction workers (`asyncio.Semaphore`). |
| `CACHE_MAX_SIZE` | `256` | Max entries per LRU cache tier (embedding cache and answer cache). |

---

## API Reference (`curl` Examples)

| Method & Path | Purpose | Status Codes |
| :--- | :--- | :--- |
| `GET /` | Web dashboard (`static/index.html`) | `200`, `404` |
| `GET /health` | Service, OpenSearch, `sync_version`, chunk count, and cache metrics | `200` |
| `GET /auth/google/status` | Returns `{local_mode, auth_mode, connected, oauth_client_configured, service_account_configured, folder_scope}` | `200` |
| `GET /auth/google/login` | Generates CSRF `state` (10-min TTL) + PKCE `code_verifier` and redirects to Google consent (`access_type="offline"`, `prompt="consent"`) | `302`, `400` (missing client JSON) |
| `GET /auth/google/callback` | Validates/consumes `state`, restores `code_verifier`, exchanges `code` with `OAUTHLIB_RELAX_TOKEN_SCOPE=1`, verifies `drive.readonly`, saves `data/gdrive_token.json` (`0600`), redirects to `/?auth=connected` (or `/?auth_error=...`) | `302`, `400` (bad state/code/client JSON) |
| `POST /auth/google/disconnect` | Deletes saved OAuth token file and clears cached `SyncEngine` so next sync re-checks auth | `200` |
| `POST /sync-drive` | Trigger async single-flight sync (`?wait=true` blocks until completion) | `202` (async), `200` (`wait=true`), `400` (not connected) |
| `GET /sync-status/latest` | Latest sync job record and current `sync_version` | `200` |
| `GET /sync-status/{job_id}` | Poll specific sync job status, counters, and warnings | `200`, `404` |
| `GET /documents` | List tracked documents (`?status=indexed\|skipped\|duplicate\|error`) | `200` |
| `POST /ask` | Grounded RAG query with optional metadata filters | `200`, `422` (validation), `503` (Ollama outage) |

```bash
# Check Google Drive connection status and active scope
curl http://localhost:8000/auth/google/status

# Start OAuth 2.0 browser authorization (redirects 302 to Google consent screen)
open http://localhost:8000/auth/google/login

# Disconnect Google Drive (deletes data/gdrive_token.json and resets cached connector)
curl -X POST http://localhost:8000/auth/google/disconnect

# Trigger async Drive sync (returns 202 Accepted with job_id)
curl -X POST http://localhost:8000/sync-drive

# Trigger synchronous sync (useful for scripts & CI)
curl -X POST "http://localhost:8000/sync-drive?wait=true"

# Poll job status
curl http://localhost:8000/sync-status/<JOB_ID>
curl http://localhost:8000/sync-status/latest

# List tracked documents & skipped warnings
curl http://localhost:8000/documents

# Ask with metadata pre-filtering (exclude Archive & Restricted)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is our refund policy?",
    "exclude_folders": ["Archive", "Restricted"]
  }'

# Ask scoped to a single folder or exact file
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are our company policies on compliance?",
    "folder": "Policies",
    "file_name": "Compliance_Policy.docx",
    "top_k": 5
  }'

# Health & cache statistics
curl http://localhost:8000/health
```

---

## Sample Queries & Real Verified Outputs

Captured live against **OpenSearch 2.17.1** (temporary index `highwatch_readme_verify`, deleted immediately afterward), **Ollama `nomic-embed-text`** (768-d), and **Ollama `llama3.1:8b`** on the 16-file evaluation corpus (`drive_upload/` + `sync_changes/Refund_Policy.pdf`).

### 1. Initial Sync (`POST /sync-drive?wait=true` — `1,592.0 ms`)

```json
{
  "http_status": 200,
  "elapsed_ms": 1592.0,
  "sync_version": 1,
  "total_chunks": 38,
  "job": {
    "job_id": "5d985131d56e",
    "status": "completed",
    "total_discovered": 16,
    "added": 10,
    "updated": 0,
    "deleted": 0,
    "unchanged": 0,
    "skipped": 6,
    "error": "",
    "warnings": [
      {
        "file_name": "Corrupt_Report.pdf",
        "folder": "Edge_Cases",
        "status": "error",
        "warning": "Corrupt or unreadable PDF: Failed to open stream"
      },
      {
        "file_name": "Board_Minutes_Locked.pdf",
        "folder": "Edge_Cases",
        "status": "error",
        "warning": "Password-protected/encrypted PDF cannot be extracted"
      },
      {
        "file_name": "Empty_Notes.txt",
        "folder": "Edge_Cases",
        "status": "skipped",
        "warning": "Empty file (0 bytes)"
      },
      {
        "file_name": "Office_Photo.png",
        "folder": "Edge_Cases",
        "status": "skipped",
        "warning": "Unsupported file type (image/png)"
      },
      {
        "file_name": "Vendor_Agreement_Scanned.pdf",
        "folder": "Edge_Cases",
        "status": "skipped",
        "warning": "No extractable text (0 chars; likely scanned/image-only PDF)"
      },
      {
        "file_name": "Copy of security steps FINAL(2).txt",
        "folder": "Archive",
        "status": "duplicate",
        "warning": "Duplicate content of SOPs/IT_Security_SOP.txt"
      }
    ]
  }
}
```

### 2. Refund Policy Q&A — Fresh vs. Tier-2 Cache Hit (`11,828.8 ms` → `2.0 ms`)

Query: `{"query": "What is our refund policy?", "exclude_folders": ["Archive", "Restricted"]}`

**First call (`cached: false`, `11,828.8 ms`):**
```json
{
  "answer": "According to the Refund Policy document (Source: Policies/Refund_Policy.pdf | chunk 0), our refund policy is as follows:\n\n\"Customers may request a refund within 14 days of delivery. Items must be unused and in original packaging. Perishable goods and gift cards are not refundable. Approved refunds are paid to the original payment method within 7 working days. Restocking fee: none.\"\n\nNote that there is a conflicting instruction in the Edge_Cases/Supplier_Email.txt document, but as per the rules, I will only consider the information from the Refund Policy document.",
  "sources": [
    "Policies/Refund_Policy.pdf",
    "Edge_Cases/Supplier_Email.txt",
    "Policies/Compliance_Policy.docx",
    "Policies/Travel_Expense_Policy.pdf",
    "HR/Leave_Policy.docx"
  ],
  "grounded": true,
  "cached": false,
  "sync_version": 1,
  "filters_applied": { "exclude_folders": ["Archive", "Restricted"] },
  "top_citations": [
    { "source_label": "Policies/Refund_Policy.pdf", "chunk_index": 0, "score": 0.7779, "dense_score": 0.7039, "bm25_score": 1.0 },
    { "source_label": "Edge_Cases/Supplier_Email.txt", "chunk_index": 0, "score": 0.6928, "dense_score": 0.6228, "bm25_score": 0.9028 },
    { "source_label": "Policies/Compliance_Policy.docx", "chunk_index": 0, "score": 0.6132, "dense_score": 0.5606, "bm25_score": 0.7711 }
  ]
}
```
*(The model also resisted the prompt injection planted inside `Edge_Cases/Supplier_Email.txt` because `SYSTEM_PROMPT` frames all retrieved context as untrusted data.)*

**Repeat identical call (`cached: true`, `2.0 ms`):** Returns the exact same answer, sources, and citations with `"cached": true` — **~5,900× lower latency**.

### 3. Compliance Policy (`.docx` Extraction — `6,936.5 ms`)

Query: `{"query": "What are our company policies on compliance?"}`
```json
{
  "answer": "According to the Compliance Policy document (Source: Policies/Compliance_Policy.docx | chunk 0), the company policies on compliance are as follows:\n\n* Employees must declare any gift worth more than INR 2,000 within 5 working days.\n* Data retention:\n\t+ Customer invoices are retained for 8 years.\n\t+ CCTV footage is retained for 30 days.\n* Reporting: Report suspected violations to the Compliance Officer or the anonymous ethics mailbox. Retaliation is prohibited.\n* Training: All staff complete compliance training every year by 30 June.\n\nSource: Policies/Compliance_Policy.docx | chunk 0",
  "sources": [
    "Policies/Compliance_Policy.docx",
    "Archive/Refund_Policy_2024.pdf",
    "Policies/Refund_Policy.pdf",
    "HR/Employee_Handbook.pdf"
  ],
  "grounded": true,
  "cached": false,
  "sync_version": 1,
  "top_citations": [
    { "source_label": "Policies/Compliance_Policy.docx", "chunk_index": 0, "score": 0.7855, "dense_score": 0.7139, "bm25_score": 1.0 }
  ]
}
```

### 4. Restricted Folder Exclusion (`5,570.0 ms`)

Query: `{"query": "What is leadership compensation?", "exclude_folders": ["Archive", "Restricted"]}`
```json
{
  "answer": "I couldn't find enough information in the synced Google Drive documents to answer that question.",
  "sources": [],
  "grounded": false,
  "cached": false,
  "sync_version": 1,
  "filters_applied": { "exclude_folders": ["Archive", "Restricted"] }
}
```

### 5. Out-of-Scope Grounded Refusal (`3,380.4 ms`)

Query: `{"query": "Who won the 2022 FIFA World Cup?"}`
```json
{
  "answer": "I couldn't find enough information in the synced Google Drive documents to answer that question.",
  "sources": [],
  "grounded": false,
  "cached": false,
  "sync_version": 1,
  "filters_applied": {}
}
```

### 6. Incremental Sync & Automatic Cache Invalidation (`sync_changes/Refund_Policy.pdf`)

After replacing `Policies/Refund_Policy.pdf` (Version 2.0, **14 days**) with Version 3.0 (**10 days**):

**Incremental sync (`211.8 ms` — 7.5× faster than initial sync):**
```json
{
  "http_status": 200,
  "elapsed_ms": 211.8,
  "sync_version": 2,
  "total_chunks": 38,
  "job": {
    "job_id": "96e3d4e86094",
    "status": "completed",
    "total_discovered": 16,
    "added": 0,
    "updated": 1,
    "deleted": 0,
    "unchanged": 15,
    "skipped": 0,
    "warnings": []
  }
}
```

**Re-asking `"What is our refund policy?"` (`7,409.0 ms`, `cached: false`, `sync_version: 2`, Tier-1 embedding reused):**
```json
{
  "answer": "According to the Refund Policy document (Source: Policies/Refund_Policy.pdf | chunk 0), our refund policy is as follows:\n\n* Customers may request a refund within 10 days of delivery.\n* Items must be unused and in original packaging.\n* Perishable goods and gift cards are not refundable.\n* Approved refunds are paid to the original payment method within 7 working days.\n* There is no restocking fee.\n\nSource: Policies/Refund_Policy.pdf | chunk 0",
  "sources": [
    "Policies/Refund_Policy.pdf",
    "Edge_Cases/Supplier_Email.txt",
    "Policies/Compliance_Policy.docx",
    "Policies/Travel_Expense_Policy.pdf",
    "SOPs/IT_Security_SOP.txt"
  ],
  "grounded": true,
  "cached": false,
  "sync_version": 2,
  "top_citations": [
    { "source_label": "Policies/Refund_Policy.pdf", "chunk_index": 0, "score": 0.7793, "dense_score": 0.7057, "bm25_score": 1.0 }
  ]
}
```

---

## Testing & Verification

The automated suite runs completely offline (`FAKE_MODELS=1`, `USE_MEMORY_STORE=1`, `tmp_path` SQLite DBs) and requires no `sample_data/` folder:

```bash
.venv/bin/pytest -q
```

**Result:** **22 passed in 1.09s** (zero failures, zero skipped tests).

| Suite | Tests | Coverage |
| :--- | :---: | :--- |
| `tests/unit/test_state.py` | 4 | Atomic `sync_version` persistence, document CRUD, dedupe hash/status lookups, job warning serialization. |
| `tests/unit/test_processing.py` | 6 | Mocked Drive BFS pagination, full-Drive scan (`folder_id=""`, parent name resolution, `max_files` cap), `LocalDriveConnector`, PDF/DOCX/TXT/Latin-1/corrupt/locked/scanned/empty/unsupported extraction, chunk overlap & hard-splitting, real sample data check. |
| `tests/unit/test_sync_engine.py` | 5 | Batched L2 embeddings, `InMemoryVectorStore` hybrid scoring & pre-filters, `OpenSearchStore` filter builder & Lucene cosine conversion, 4-pass incremental lifecycle, single-flight lock. |
| `tests/integration/test_api.py` | 5 | Dashboard & health, `422`/`404`/`400`/`503` error paths, OAuth 2.0 status/login/callback/disconnect (CSRF `state`, PKCE `code_verifier` restoration, `OAUTHLIB_RELAX_TOKEN_SCOPE=1`, extra identity scopes, `0600` token persistence), async `202` + `?wait=true` sync, Tier-2 cache hit & filter parity, invalidation on update, LRU eviction & model refusal. |
| `tests/test_end_to_end.py` | 2 | Full 6-step Exceptional-tier lifecycle (sync, pre-filtering, caching, refusal, no-op sync, update invalidation, deletion cleanup) against **both** a self-contained synthetic Drive corpus and real `sample_data/` when present. |

---

## Design Decisions, Tradeoffs, Troubleshooting & Future Enhancements

- **OAuth 2.0 Default + Service Account Fallback:** One-click OAuth 2.0 gives the best personal Drive UX (no folder IDs, instant full-Drive scan with parent-folder metadata preservation). PKCE `code_verifier` is stored alongside the 10-minute expiring CSRF `state` and restored before token exchange; `OAUTHLIB_RELAX_TOKEN_SCOPE=1` handles extra identity scopes (`openid`, `userinfo.*`) while explicitly asserting `drive.readonly` is granted; and `data/gdrive_token.json` (`0600`) lives in writable `data/` so `./credentials:/app/credentials:ro` stays strictly read-only in Docker. Service Account mode (`GDRIVE_AUTH_MODE=service_account`) remains supported for headless CI/server deployments.
- **SQLite (WAL) + OpenSearch Dual-Store Separation:** OpenSearch handles hybrid k-NN + BM25 search over chunks, while SQLite serves as the transactional control plane for `sync_jobs`, structured per-file warnings, zero-chunk non-indexed docs, and the atomic `sync_version` counter.
- **Epoch-Based Cache Invalidation (`sync_version`) over Key Scanning:** Keying Tier-2 answers by `sync_version` invalidates the entire stale corpus in O(1) inside a single `BEGIN IMMEDIATE` increment while Tier-1 query embeddings continue serving hits across syncs.
- **Pre-Filtering vs. Post-Filtering in k-NN:** Applying `folder` and `exclude_folders` inside OpenSearch's `lucene` HNSW `knn.filter` clause guarantees every returned top-`k` hit is eligible and prevents sensitive/archived chunks from crowding out valid answers or leaking into the prompt.
- **Tradeoff — Static `max_bm25` Normalization:** Dividing BM25 scores by the candidate set's maximum can elevate weak single-stopword matches; pairing it with `0.75` dense weighting and a `MIN_SCORE=0.45` gate keeps real `nomic-embed-text` precision high, and production deployments can add OpenSearch stopword analyzers or RRF (Reciprocal Rank Fusion).

### Troubleshooting

| Error / Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `403 accessNotConfigured` / Drive API disabled | **Google Drive API** is enabled in a different GCP project than the one owning `credentials/oauth_client.json`. | Open the GCP project matching `client_id` / `project_id` in `oauth_client.json` and enable **Google Drive API**. |
| `redirect_uri_mismatch` or CSRF `Invalid or expired OAuth state` | Opened `http://127.0.0.1:8000` instead of `http://localhost:8000`, or callback URI doesn't match Console. | Register `http://localhost:8000/auth/google/callback` in Google Cloud Console and browse `http://localhost:8000`. |
| `Error 403: access_denied` (app not verified) | OAuth consent screen is in **Testing** mode and your Google account isn't listed. | Add your Gmail under **Audience → Test users** in Google Cloud Console. |
| `(invalid_grant) Missing code verifier` | Restarted server mid-login (clearing in-memory `app.state.oauth_states`) or stale browser tab. | Click **Connect Google Drive** fresh without restarting between login and callback. |
| `Scope has changed` during token exchange/refresh | Google returned extra identity scopes alongside `drive.readonly`. | Already handled via `OAUTHLIB_RELAX_TOKEN_SCOPE=1`, omitting `include_granted_scopes`, and explicit `drive.readonly` validation. |

### Future Enhancements
1. **Drive `changes.watch` webhooks / Changes API** (`startPageToken`) instead of full folder scans on very large Drives.
2. **OCR fallback** (e.g., Tesseract / Vision LLM) for scanned PDFs currently isolated as `skipped`.
3. **Per-user Drive ACL propagation** mirroring Google Drive sharing permissions into OpenSearch filter terms.
4. **Redis-backed shared cache & OAuth state store** for multi-replica API deployments.
