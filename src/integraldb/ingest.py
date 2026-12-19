"""Sync a source into the store: new and changed files are (re)processed, deleted files are removed,
failures are recorded with their real cause and retried a limited number of times."""

from __future__ import annotations

import hashlib
import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import Settings
from .pdf import chunk_pages, is_scanned, read_pages, sha256
from .providers import Extraction, Provider
from .sources import RemoteFile, Source
from .store import DocContent, Store, now

log = logging.getLogger(__name__)


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    needs_ocr: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    skipped_failed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{len(v)} {k.replace('_', ' ')}" for k, v in self.__dict__.items() if v]
        return ", ".join(parts) or "nothing to do"


def _error_text(exc: BaseException) -> str:
    """The real cause, not a wrapper like RetryError."""
    root = exc
    while root.__cause__ is not None:
        root = root.__cause__
    msg = f"{type(root).__name__}: {root}"
    return msg if root is exc else f"{type(exc).__name__}: {exc} <- {msg}"


def merge_extractions(parts: list[Extraction]) -> Extraction:
    suppliers = Counter(p.supplier_name.strip() for p in parts if p.supplier_name and p.supplier_name.strip())
    kinds = Counter(p.document_type for p in parts)
    products, seen = [], set()
    for p in parts:
        for prod in p.products:
            key = prod.name.strip().lower()
            if key not in seen:
                seen.add(key)
                products.append(prod)
    return Extraction(
        supplier_name=suppliers.most_common(1)[0][0] if suppliers else None,
        document_type=kinds.most_common(1)[0][0] if kinds else "other",
        products=products,
        line_items=[it for p in parts for it in p.line_items],
    )


def process_file(path: Path, folder: str, provider: Provider, settings: Settings) -> tuple[DocContent, int, bool]:
    """Returns (content, page count, scanned)."""
    pages = read_pages(path)
    if is_scanned(pages):
        return DocContent(supplier=None), len(pages), True
    numbered = [(i + 1, t) for i, t in enumerate(pages) if t.strip()]
    step = settings.pages_per_extraction
    parts = [provider.extract(numbered[i:i + step], folder) for i in range(0, len(numbered), step)]
    ex = merge_extractions(parts)
    chunks = chunk_pages(pages, settings.chunk_chars, settings.chunk_overlap)
    embeddings = provider.embed([t for _, t in chunks]) if chunks else None
    content = DocContent(
        supplier=ex.supplier_name,
        products=[{"name": p.name, "category": p.category, "specs": [s.model_dump() for s in p.specs],
                   "highlights": p.highlights, "page": p.page} for p in ex.products],
        line_items=[it.model_dump() for it in ex.line_items if it.description.strip()],
        chunks=chunks, embeddings=embeddings)
    return content, len(pages), False


def sync(store: Store, provider: Provider, source: Source, settings: Settings, *,
         retry_failed: bool = False, limit: int | None = None,
         progress: Callable[[str], None] = lambda m: None) -> SyncReport:
    store.check_embedding_model(provider.embedding_id)
    report = SyncReport()
    files_dir = settings.files_dir / hashlib.sha1(source.name.encode()).hexdigest()[:10]
    files_dir.mkdir(parents=True, exist_ok=True)

    remote: dict[str, RemoteFile] = {f.source_id: f for f in source.list()}

    # deletions: gone from the source means gone from answers
    for doc in store.documents(source.name):
        if doc["source_id"] not in remote:
            store.delete_document(doc["id"])
            if doc["local_path"]:
                Path(doc["local_path"]).unlink(missing_ok=True)
            report.removed.append(doc["name"])
            progress(f"removed {doc['name']}")
    store.prune_suppliers()

    processed = 0
    for sid, rf in remote.items():
        doc = store.get_document(source.name, sid)
        if doc and doc["modified"] == rf.modified and doc["status"] in ("ok", "needs_ocr"):
            report.unchanged.append(rf.name)
            continue
        same_failed = bool(doc and doc["error"] and doc["failed_modified"] == rf.modified)
        if same_failed and doc["attempts"] >= settings.max_attempts and not retry_failed:
            report.skipped_failed.append(rf.name)
            continue
        if limit is not None and processed >= limit:
            break
        processed += 1

        local = files_dir / f"{hashlib.sha1(sid.encode()).hexdigest()[:16]}.pdf"
        doc_id = store.upsert_document(source.name, sid, name=rf.name, folder=rf.folder)
        attempts = (doc["attempts"] if same_failed else 0) + 1
        try:
            progress(f"processing {rf.name}")
            tmp = local.with_suffix(".part")
            rf.fetch(tmp)
            os.replace(tmp, local)
            digest = sha256(local)
            if doc and doc["sha256"] == digest and doc["status"] in ("ok", "needs_ocr"):
                store.upsert_document(source.name, sid, modified=rf.modified, local_path=str(local))
                report.unchanged.append(rf.name)      # touched but identical bytes: no API spend
                continue
            content, pages, scanned = process_file(local, rf.folder, provider, settings)
            status = "needs_ocr" if scanned else "ok"
            store.replace_content(doc_id, content, modified=rf.modified, sha256=digest, local_path=str(local),
                                  status=status, error=None, failed_modified=None, attempts=0, pages=pages,
                                  ingested_at=now())
            had_content = bool(doc and doc["status"] in ("ok", "needs_ocr"))
            (report.needs_ocr if scanned else (report.updated if had_content else report.added)).append(rf.name)
        except Exception as exc:  # recorded per document; one bad file never stops the sync
            err = _error_text(exc)
            log.warning("failed %s: %s", rf.name, err)
            fields = dict(status="error", error=err, attempts=attempts, failed_modified=rf.modified)
            if doc and doc["status"] == "ok":
                # keep answering from the previous good version, but say the update failed
                fields["status"] = "ok"
                fields["error"] = f"update failed, previous version kept: {err}"
            store.upsert_document(source.name, sid, **fields)
            report.failed[rf.name] = err
    store.prune_suppliers()
    return report
