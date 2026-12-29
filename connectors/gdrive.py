from __future__ import annotations

import hashlib
import io
import mimetypes
import os
import threading
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from api import config as C

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
DRIVE_READONLY_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

_EXPLICIT_MIME_MAP: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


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
    """Google Drive v3 connector using a Service Account and thread-local clients."""

    def __init__(
        self,
        service_account_file: str,
        folder_id: str,
        service_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.service_account_file = service_account_file
        self.folder_id = folder_id
        self._service_factory = service_factory
        self._local = threading.local()

    def _get_service(self) -> Any:
        service = getattr(self._local, "service", None)
        if service is not None:
            return service
        if self._service_factory is not None:
            service = self._service_factory()
        else:
            creds = service_account.Credentials.from_service_account_file(
                self.service_account_file,
                scopes=DRIVE_READONLY_SCOPES,
            )
            service = build("drive", "v3", credentials=creds, cache_discovery=False)
        self._local.service = service
        return service

    def list_files(self) -> List[DriveFile]:
        service = self._get_service()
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
    """Return LocalDriveConnector when LOCAL_DRIVE_DIR is set, else GoogleDriveConnector."""
    if C.LOCAL_DRIVE_DIR:
        return LocalDriveConnector(C.LOCAL_DRIVE_DIR)

    if not C.GDRIVE_SERVICE_ACCOUNT_FILE or not os.path.isfile(C.GDRIVE_SERVICE_ACCOUNT_FILE):
        raise FileNotFoundError(
            f"Google Drive service account file not found: {C.GDRIVE_SERVICE_ACCOUNT_FILE!r}"
        )
    if not C.GDRIVE_FOLDER_ID:
        raise ValueError("GDRIVE_FOLDER_ID must be set when LOCAL_DRIVE_DIR is empty")

    return GoogleDriveConnector(
        service_account_file=C.GDRIVE_SERVICE_ACCOUNT_FILE,
        folder_id=C.GDRIVE_FOLDER_ID,
    )
