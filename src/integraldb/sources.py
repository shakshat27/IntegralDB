"""Where documents come from: a local folder, or Google Drive folders (read-only service account)."""

from __future__ import annotations

import io
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Protocol


@dataclass
class RemoteFile:
    source_id: str
    name: str
    folder: str
    modified: str
    fetch: Callable[[Path], None]     # write the file's bytes to this path


class Source(Protocol):
    name: str

    def list(self) -> Iterator[RemoteFile]: ...


class FolderSource:
    """Every PDF under ``root``; the first sub-folder is the document's folder (e.g. pricing/, specs/)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"not a folder: {self.root}")
        self.name = f"folder:{self.root.as_posix()}"

    def list(self) -> Iterator[RemoteFile]:
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or p.suffix.lower() != ".pdf":
                continue
            rel = p.relative_to(self.root)
            st = p.stat()
            yield RemoteFile(source_id=rel.as_posix(), name=p.name,
                             folder=rel.parts[0] if len(rel.parts) > 1 else "",
                             modified=f"{st.st_mtime_ns}:{st.st_size}",
                             fetch=lambda dest, src=p: shutil.copyfile(src, dest))


class DriveSource:
    """PDFs in the configured Drive folders, read with a service account (drive.readonly scope)."""

    SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
    name = "drive"

    def __init__(self, service_account_file: Path, folders: dict[str, str], service=None) -> None:
        if not folders:
            raise ValueError("no Drive folders configured (INTEGRALDB_DRIVE_FOLDERS=pricing=<id>,specs=<id>)")
        self.folders = folders
        if service is None:
            from google.oauth2 import service_account
            from googleapiclient.discovery import build

            if not Path(service_account_file).is_file():
                raise FileNotFoundError(f"service account file not found: {service_account_file}")
            creds = service_account.Credentials.from_service_account_file(str(service_account_file), scopes=self.SCOPES)
            service = build("drive", "v3", credentials=creds, cache_discovery=False)
        self.service = service

    def list(self) -> Iterator[RemoteFile]:
        for folder, folder_id in self.folders.items():
            token = None
            while True:
                resp = self.service.files().list(
                    q=f"'{folder_id}' in parents and mimeType='application/pdf' and trashed=false",
                    fields="nextPageToken, files(id, name, modifiedTime, md5Checksum)",
                    includeItemsFromAllDrives=True, supportsAllDrives=True, pageToken=token).execute()
                for f in resp.get("files", []):
                    yield RemoteFile(source_id=f["id"], name=f["name"], folder=folder,
                                     modified=f.get("md5Checksum") or f.get("modifiedTime", ""),
                                     fetch=lambda dest, fid=f["id"]: self._download(fid, dest))
                token = resp.get("nextPageToken")
                if not token:
                    break

    def _download(self, file_id: str, dest: Path) -> None:
        from googleapiclient.http import MediaIoBaseDownload

        buf = io.BytesIO()
        dl = MediaIoBaseDownload(buf, self.service.files().get_media(fileId=file_id, supportsAllDrives=True))
        done = False
        while not done:
            _, done = dl.next_chunk()
        dest.write_bytes(buf.getvalue())
