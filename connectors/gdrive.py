from __future__ import annotations

import hashlib
import io
import mimetypes
import os
import tempfile
import threading
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials as OAuthCredentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from api import config as C

os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
DRIVE_READONLY_SCOPES = DRIVE_SCOPES

_EXPLICIT_MIME_MAP: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def save_oauth_credentials(creds: Any, token_file: str) -> None:
    """Atomically write OAuth credentials JSON to token_file with mode 0o600."""
    abs_path = os.path.abspath(token_file)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".gdrive_token_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(creds.to_json())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def load_oauth_credentials(token_file: str) -> Optional[Any]:
    """Load and auto-refresh OAuth credentials from token_file; return None if unusable."""
    if not token_file or not os.path.isfile(token_file):
        return None
    try:
        creds = OAuthCredentials.from_authorized_user_file(token_file)
    except Exception:
        return None

    if creds.scopes and DRIVE_SCOPES[0] not in creds.scopes:
        return None

    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(GoogleAuthRequest())
            save_oauth_credentials(creds, token_file)
        except Exception:
            return None

    return creds if creds.valid else None


def build_oauth_flow(
    client_file: str,
    redirect_uri: str,
    state: Optional[str] = None,
) -> Flow:
    """Construct a Google OAuth 2.0 Flow for read-only Drive access."""
    return Flow.from_client_secrets_file(
        client_file,
        scopes=DRIVE_SCOPES,
        state=state,
        redirect_uri=redirect_uri,
    )


def resolve_auth_mode() -> str:
    """Determine active Drive auth mode: local, oauth, service_account, or unconfigured."""
    if C.LOCAL_DRIVE_DIR:
        return "local"

    mode = (C.GDRIVE_AUTH_MODE or "auto").strip().lower()
    if mode == "oauth":
        return "oauth"
    if mode == "service_account":
        return "service_account"

    oauth_token_exists = bool(C.GDRIVE_TOKEN_FILE and os.path.isfile(C.GDRIVE_TOKEN_FILE))
    oauth_client_exists = bool(
        C.GDRIVE_OAUTH_CLIENT_FILE and os.path.isfile(C.GDRIVE_OAUTH_CLIENT_FILE)
    )
    sa_exists = bool(
        C.GDRIVE_SERVICE_ACCOUNT_FILE and os.path.isfile(C.GDRIVE_SERVICE_ACCOUNT_FILE)
    )

    if oauth_token_exists or (oauth_client_exists and not sa_exists):
        return "oauth"
    if sa_exists:
        return "service_account"
    return "unconfigured"


@dataclass
class DriveFile:
    doc_id: str
    file_name: str
    folder: str
    mime_type: str
    modified_time: str
    size: int = 0
    source: str = "gdrive"
    local_path: Optional[str] = None


class BaseDriveConnector(ABC):
    @abstractmethod
    def list_files(self) -> List[DriveFile]:
        """Return all discovered files sorted deterministically by (folder, file_name)."""

    @abstractmethod
    def download_file(self, file_meta: DriveFile) -> bytes:
        """Download and return the raw bytes for a discovered file."""


class GoogleDriveConnector(BaseDriveConnector):
    """Google Drive v3 connector supporting OAuth 2.0, Service Account, and full-Drive scan."""

    def __init__(
        self,
        service_account_file: Optional[str] = None,
        folder_id: str = "",
        credentials: Any = None,
        token_file: Optional[str] = None,
        max_files: int = 200,
        service_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.service_account_file = service_account_file
        self.folder_id = (folder_id or "").strip()
        self.credentials = credentials
        self.token_file = token_file
        self.max_files = max(1, int(max_files)) if max_files is not None else 200
        self._service_factory = service_factory
        self._local = threading.local()

    def _resolve_credentials(self) -> Any:
        if self.credentials is not None:
            return self.credentials
        if self.token_file:
            creds = load_oauth_credentials(self.token_file)
            if creds is None:
                raise ValueError(
                    "Google Drive is not connected yet. Click 'Connect Google Drive' "
                    "(GET /auth/google/login) to authorize access."
                )
            return creds
        if self.service_account_file:
            return service_account.Credentials.from_service_account_file(
                self.service_account_file,
                scopes=DRIVE_SCOPES,
            )
        raise ValueError("No Google Drive credentials configured.")

    def _get_service(self) -> Any:
        service = getattr(self._local, "service", None)
        if service is not None:
            return service
        if self._service_factory is not None:
            service = self._service_factory()
        else:
            creds = self._resolve_credentials()
            service = build("drive", "v3", credentials=creds, cache_discovery=False)
        self._local.service = service
        return service

    def _list_folder_tree(self, service: Any) -> List[DriveFile]:
        discovered: List[DriveFile] = []
        queue: Deque[Tuple[str, str]] = deque([(self.folder_id, "")])
        visited_folders: Set[str] = set()

        while queue:
            current_folder_id, folder_rel_path = queue.popleft()
            if current_folder_id in visited_folders:
                continue
            visited_folders.add(current_folder_id)

            page_token: Optional[str] = None
            while True:
                kwargs: Dict[str, Any] = {
                    "q": f"'{current_folder_id}' in parents and trashed = false",
                    "fields": "nextPageToken, files(id, name, mimeType, modifiedTime, size)",
                    "pageSize": 100,
                    "supportsAllDrives": True,
                    "includeItemsFromAllDrives": True,
                }
                if page_token:
                    kwargs["pageToken"] = page_token

                response = service.files().list(**kwargs).execute()
                for item in response.get("files", []):
                    item_id = item["id"]
                    name = item.get("name", "")
                    mime_type = item.get("mimeType", "")
                    if mime_type == GOOGLE_FOLDER_MIME:
                        child_path = f"{folder_rel_path}/{name}" if folder_rel_path else name
                        queue.append((item_id, child_path))
                    else:
                        discovered.append(
                            DriveFile(
                                doc_id=item_id,
                                file_name=name,
                                folder=folder_rel_path,
                                mime_type=mime_type,
                                modified_time=item.get("modifiedTime", ""),
                                size=int(item.get("size") or 0),
                                source="gdrive",
                            )
                        )

                page_token = response.get("nextPageToken")
                if not page_token:
                    break

        discovered.sort(key=lambda f: (f.folder, f.file_name))
        return discovered

    def _list_entire_drive(self, service: Any) -> List[DriveFile]:
        # Step 1: Index all non-trashed folder names so files preserve immediate parent labels.
        folder_names: Dict[str, str] = {}
        page_token: Optional[str] = None
        while True:
            kwargs: Dict[str, Any] = {
                "q": f"mimeType = '{GOOGLE_FOLDER_MIME}' and trashed = false",
                "fields": "nextPageToken, files(id, name, parents)",
                "pageSize": 100,
                "supportsAllDrives": True,
                "includeItemsFromAllDrives": True,
            }
            if page_token:
                kwargs["pageToken"] = page_token

            response = service.files().list(**kwargs).execute()
            for item in response.get("files", []):
                folder_id = item.get("id")
                if folder_id:
                    folder_names[folder_id] = item.get("name", "")
            page_token = response.get("nextPageToken")
            if not page_token:
                break

        # Step 2: Paginate all non-trashed non-folder files up to self.max_files.
        discovered: List[DriveFile] = []
        page_token = None
        while len(discovered) < self.max_files:
            remaining = self.max_files - len(discovered)
            kwargs = {
                "q": f"mimeType != '{GOOGLE_FOLDER_MIME}' and trashed = false",
                "fields": "nextPageToken, files(id, name, mimeType, modifiedTime, size, parents)",
                "pageSize": min(100, remaining),
                "supportsAllDrives": True,
                "includeItemsFromAllDrives": True,
            }
            if page_token:
                kwargs["pageToken"] = page_token

            response = service.files().list(**kwargs).execute()
            for item in response.get("files", []):
                if len(discovered) >= self.max_files:
                    break
                parents = item.get("parents") or []
                folder_label = folder_names.get(parents[0], "") if parents else ""
                discovered.append(
                    DriveFile(
                        doc_id=item["id"],
                        file_name=item.get("name", ""),
                        folder=folder_label,
                        mime_type=item.get("mimeType", ""),
                        modified_time=item.get("modifiedTime", ""),
                        size=int(item.get("size") or 0),
                        source="gdrive",
                    )
                )

            page_token = response.get("nextPageToken")
            if not page_token:
                break

        discovered.sort(key=lambda f: (f.folder, f.file_name))
        return discovered

    def list_files(self) -> List[DriveFile]:
        service = self._get_service()
        if self.folder_id:
            return self._list_folder_tree(service)
        return self._list_entire_drive(service)

    def download_file(self, file_meta: DriveFile) -> bytes:
        service = self._get_service()
        if file_meta.mime_type == GOOGLE_DOC_MIME:
            request = service.files().export_media(
                fileId=file_meta.doc_id,
                mimeType="text/plain",
            )
        else:
            request = service.files().get_media(
                fileId=file_meta.doc_id,
                supportsAllDrives=True,
            )

        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue()


class LocalDriveConnector(BaseDriveConnector):
    """Local filesystem mirror of a Google Drive root folder for offline demos/tests."""

    def __init__(self, root_dir: str) -> None:
        if not root_dir or not os.path.isdir(root_dir):
            raise FileNotFoundError(f"Local drive directory not found: {root_dir}")
        self.root_dir = os.path.abspath(root_dir)

    def _guess_mime(self, file_name: str) -> str:
        ext = os.path.splitext(file_name)[1].lower()
        if ext in _EXPLICIT_MIME_MAP:
            return _EXPLICIT_MIME_MAP[ext]
        guessed, _ = mimetypes.guess_type(file_name)
        return guessed or "application/octet-stream"

    def list_files(self) -> List[DriveFile]:
        discovered: List[DriveFile] = []

        for dirpath, dirnames, filenames in os.walk(self.root_dir):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                full_path = os.path.join(dirpath, fname)
                rel_path = os.path.relpath(full_path, self.root_dir).replace(os.sep, "/")
                parent_rel = os.path.dirname(rel_path)
                if parent_rel == ".":
                    parent_rel = ""

                st = os.stat(full_path)
                modified_time = datetime.fromtimestamp(
                    st.st_mtime, tz=timezone.utc
                ).isoformat()
                doc_id = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16]

                discovered.append(
                    DriveFile(
                        doc_id=doc_id,
                        file_name=fname,
                        folder=parent_rel,
                        mime_type=self._guess_mime(fname),
                        modified_time=modified_time,
                        size=int(st.st_size),
                        source="gdrive",
                        local_path=full_path,
                    )
                )

        discovered.sort(key=lambda f: (f.folder, f.file_name))
        return discovered

    def download_file(self, file_meta: DriveFile) -> bytes:
        if not file_meta.local_path:
            raise ValueError(f"Missing local_path for local file {file_meta.file_name!r}")
        with open(file_meta.local_path, "rb") as fh:
            return fh.read()


def get_connector() -> BaseDriveConnector:
    """Return LocalDriveConnector or GoogleDriveConnector (OAuth 2.0 or Service Account)."""
    if C.LOCAL_DRIVE_DIR:
        return LocalDriveConnector(C.LOCAL_DRIVE_DIR)

    auth_mode = resolve_auth_mode()
    if auth_mode == "oauth":
        creds = load_oauth_credentials(C.GDRIVE_TOKEN_FILE)
        if creds is None:
            raise ValueError(
                "Google Drive is not connected yet. Click 'Connect Google Drive' "
                "(GET /auth/google/login) to authorize access."
            )
        return GoogleDriveConnector(
            token_file=C.GDRIVE_TOKEN_FILE,
            folder_id=C.GDRIVE_FOLDER_ID,
            max_files=C.GDRIVE_MAX_FILES,
        )

    if auth_mode == "service_account":
        if not C.GDRIVE_SERVICE_ACCOUNT_FILE or not os.path.isfile(C.GDRIVE_SERVICE_ACCOUNT_FILE):
            raise FileNotFoundError(
                f"Google Drive service account file not found: {C.GDRIVE_SERVICE_ACCOUNT_FILE!r}"
            )
        return GoogleDriveConnector(
            service_account_file=C.GDRIVE_SERVICE_ACCOUNT_FILE,
            folder_id=C.GDRIVE_FOLDER_ID,
            max_files=C.GDRIVE_MAX_FILES,
        )

    raise ValueError(
        "Google Drive is not connected yet. Click 'Connect Google Drive' "
        "(GET /auth/google/login) or configure credentials/service_account.json."
    )
