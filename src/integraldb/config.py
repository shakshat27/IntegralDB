"""Settings from environment variables (or a local .env file). Secrets are never read from code."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # validation_alias is what pydantic-settings v2 actually reads; Field(env=...) is ignored in v2
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore",
                                      populate_by_name=True)

    data_dir: Path = Field(Path("data"), validation_alias="INTEGRALDB_DATA_DIR")
    provider: Literal["openai", "fake"] = Field("openai", validation_alias="INTEGRALDB_PROVIDER")

    openai_api_key: str | None = Field(None, validation_alias="OPENAI_API_KEY")
    generation_model: str = Field("gpt-5-mini", validation_alias="INTEGRALDB_GENERATION_MODEL")
    embedding_model: str = Field("text-embedding-3-small", validation_alias="INTEGRALDB_EMBEDDING_MODEL")

    # Google Drive (optional): a service account with read access to the folders
    google_service_account_file: Path | None = Field(None, validation_alias="GOOGLE_SERVICE_ACCOUNT_FILE")
    # "pricing=<folder id>,specs=<folder id>"
    drive_folders: str = Field("", validation_alias="INTEGRALDB_DRIVE_FOLDERS")

    pages_per_extraction: int = Field(6, ge=1, le=40)   # long price lists are extracted in page batches
    chunk_chars: int = Field(1200, ge=200)
    chunk_overlap: int = Field(200, ge=0)
    max_attempts: int = Field(3, ge=1)                   # failed documents are retried this often

    @property
    def db_path(self) -> Path:
        return self.data_dir / "integraldb.sqlite"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    def drive_folder_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for part in filter(None, (p.strip() for p in self.drive_folders.split(","))):
            name, _, fid = part.partition("=")
            if not fid:
                raise ValueError(f"INTEGRALDB_DRIVE_FOLDERS entry {part!r} must look like name=<folder id>")
            out[name.strip()] = fid.strip()
        return out
