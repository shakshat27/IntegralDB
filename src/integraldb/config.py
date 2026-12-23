"""Settings from environment variables (or a local .env file). Secrets are never read from code."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def ollama_url(value: str) -> str:
    """OLLAMA_HOST as a base URL, following Ollama's own rules: scheme, port and even host are optional,
    and a listen-on-everything address (0.0.0.0) means "this machine" to a client."""
    value = value.strip()
    if value == "ollama.com":
        return "https://ollama.com:443"
    has_scheme = "://" in value
    if not has_scheme and value.count(":") > 1 and not value.startswith("["):
        value = f"[{value}]"        # bare IPv6 address
    try:
        parts = urlsplit(value if has_scheme else f"http://{value}")
        host, port = parts.hostname or "127.0.0.1", parts.port
    except ValueError as exc:
        raise ValueError(f"OLLAMA_HOST {value!r} is not a valid address: {exc}") from None
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"OLLAMA_HOST {value!r} must be host:port or an http(s) URL")
    if port is None:
        port = {"http": 80, "https": 443}[parts.scheme] if has_scheme else 11434
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"{parts.scheme}://{f'[{host}]' if ':' in host else host}:{port}{parts.path.rstrip('/')}"


class Settings(BaseSettings):
    # validation_alias is what pydantic-settings v2 actually reads; Field(env=...) is ignored in v2
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore",
                                      populate_by_name=True)

    data_dir: Path = Field(Path("data"), validation_alias="INTEGRALDB_DATA_DIR")
    provider: Literal["ollama", "fake"] = Field("ollama", validation_alias="INTEGRALDB_PROVIDER")

    # shared with the Ollama tools themselves, so it takes every form they accept ("0.0.0.0:11434", "pc:11434")
    ollama_host: str = Field("http://127.0.0.1:11434", validation_alias="OLLAMA_HOST")
    generation_model: str = Field("qwen3:8b", min_length=1, validation_alias="INTEGRALDB_GENERATION_MODEL")
    embedding_model: str = Field("embeddinggemma:300m", min_length=1, validation_alias="INTEGRALDB_EMBEDDING_MODEL")
    num_ctx: int = Field(8192, ge=2048, validation_alias="INTEGRALDB_NUM_CTX")
    timeout: float = Field(900, gt=0, validation_alias="INTEGRALDB_TIMEOUT")       # seconds, per request
    # cosine floor for text sharing no word with the question; default depends on the embedding model
    min_similarity: float | None = Field(None, ge=-1, le=1, validation_alias="INTEGRALDB_MIN_SIMILARITY")
    # Ollama's cloud models send the prompt to ollama.com: supplier documents must not go there by accident
    allow_cloud: bool = Field(False, validation_alias="INTEGRALDB_ALLOW_CLOUD")

    # Google Drive (optional): a service account with read access to the folders
    google_service_account_file: Path | None = Field(None, validation_alias="GOOGLE_SERVICE_ACCOUNT_FILE")
    # "pricing=<folder id>,specs=<folder id>"
    drive_folders: str = Field("", validation_alias="INTEGRALDB_DRIVE_FOLDERS")

    # one page per request: a small model loses rows on longer inputs, and the page number is then certain
    pages_per_extraction: int = Field(1, ge=1, le=40, validation_alias="INTEGRALDB_PAGES_PER_EXTRACTION")
    chunk_chars: int = Field(1200, ge=200, validation_alias="INTEGRALDB_CHUNK_CHARS")
    chunk_overlap: int = Field(200, ge=0, validation_alias="INTEGRALDB_CHUNK_OVERLAP")
    max_attempts: int = Field(3, ge=1, validation_alias="INTEGRALDB_MAX_ATTEMPTS")   # per version of a document

    @field_validator("ollama_host")
    @classmethod
    def _host(cls, v: str) -> str:
        return ollama_url(v)

    @model_validator(mode="after")
    def _overlap(self) -> "Settings":
        if self.chunk_overlap > self.chunk_chars // 2:
            raise ValueError("INTEGRALDB_CHUNK_OVERLAP must be at most half of INTEGRALDB_CHUNK_CHARS")
        return self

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
