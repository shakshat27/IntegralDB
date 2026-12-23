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
from .pdf import chunk_pages, is_scanned, pages_without_text, read_pages, sha256
from .providers import Extraction, LineItem, OutputError, Product, Provider, ProviderError, ProviderUnavailable
from .sources import RemoteFile, Source
from .store import DocContent, EmbeddingMismatch, Store, now
from .suppliers import supplier_key
from .text import match_keys, number_values, tokens

log = logging.getLogger(__name__)

HEADER_CHARS = 500        # how much of page 1 (supplier, title, validity) accompanies every later piece
MIN_SPLIT_CHARS = 300     # don't cut a page into pieces smaller than this


INCOMPLETE = "price rows and specs not extracted from page(s)"
MAX_FAILURES_IN_A_ROW = 3    # then it is not about single pages: don't wait for a timeout on every one


class EmptySource(RuntimeError):
    pass


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    needs_ocr: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)      # indexed, but with something to know about
    skipped_failed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{len(v)} {k.replace('_', ' ')}" for k, v in self.__dict__.items() if v and k != "notes"]
        return ", ".join(parts) or "nothing to do"


def _error_text(exc: BaseException) -> str:
    """The real cause, not a wrapper like RetryError."""
    root = exc
    while root.__cause__ is not None:
        root = root.__cause__
    msg = f"{type(root).__name__}: {root}"
    return msg if root is exc else f"{type(exc).__name__}: {exc} <- {msg}"


def _known(value: str | None) -> str | None:
    """Models write "N/A" or "unknown" where they were asked for null."""
    value = (value or "").strip()
    return None if value.lower() in ("", "null", "none", "n/a", "na", "unknown", "-") else value


def merge_extractions(parts: list[Extraction]) -> Extraction:
    """``parts`` in document order. The first named supplier wins: the issuer is on page 1, while a later
    page may name a manufacturer or a customer."""
    suppliers = [name for p in parts if (name := _known(p.supplier_name))]
    kinds = Counter(p.document_type for p in parts)
    products: dict[str, Product] = {}
    for prod in (prod for p in parts for prod in p.products):
        have = products.setdefault(prod.name.strip().lower(), prod)
        if have is not prod:          # the same product continued on another page
            seen = {(s.name.lower(), s.value.lower()) for s in have.specs}
            have.specs.extend(s for s in prod.specs if (s.name.lower(), s.value.lower()) not in seen)
            have.highlights.extend(h for h in prod.highlights if h not in have.highlights)
    return Extraction(
        supplier_name=suppliers[0] if suppliers else None,
        document_type=kinds.most_common(1)[0][0] if kinds else "other",
        products=list(products.values()),
        line_items=[it for p in parts for it in p.line_items],
    )


def _squash(text: str) -> str:
    return "".join(text.split()).lower()


def check_items(items: list[LineItem], pages: list[tuple[int, str]]) -> tuple[list[LineItem], int]:
    """Keep only what is really printed. A model can invent or misread a price, and a price row is shown and
    ranked as fact, so its price must occur on the page it is cited to. Returns (rows, number dropped);
    text of a dropped row is still found by text search."""
    facts = [(n, number_values(t), match_keys(t), _squash(t)) for n, t in pages]
    out, seen, dropped = [], set(), 0
    for it in items:
        words = set(tokens(it.description))
        price = it.price if it.price and it.price > 0 else None      # 0 stands for "on request", not for free
        found = [f for f in facts if (price is None or price in f[1]) and 2 * sum(w in f[2] or w in f[3] for w in words) >= len(words)]
        if not words or not found:
            dropped += 1
            continue
        sku = _known(it.sku)
        # the page the model named if the row is there, else where it really is; one with the part number first
        page, numbers, _, squashed = min(found, key=lambda f: (bool(sku) and _squash(sku) not in f[3], f[0] != it.page))
        row = it.model_copy(update=dict(
            price=price, page=page, description=it.description.strip(),
            sku=sku if sku and _squash(sku) in squashed else None,
            min_qty=it.min_qty if it.min_qty in numbers else None,
            currency=_known(it.currency), unit=_known(it.unit)))
        key = tuple(row.model_dump().values())
        if key not in seen:          # a page that was split can yield a row twice
            seen.add(key)
            out.append(row)
    return out, dropped


def _halves(pages: list[tuple[int, str]]) -> tuple[list, list, str] | None:
    """Two smaller batches, and the top of the page if one page had to be cut (it holds the column titles)."""
    if len(pages) > 1:
        mid = len(pages) // 2
        return pages[:mid], pages[mid:], ""
    (no, text), = pages
    if len(text) < 2 * MIN_SPLIT_CHARS:
        return None
    mid = len(text) // 2
    cut = text.find("\n", mid)
    if cut < 0 or cut > len(text) - 50:
        cut = text.rfind("\n", 50, mid)
    if cut < 0:
        cut = text.find(" ", mid)
    if cut < 0:
        cut = mid
    return [(no, text[:cut])], [(no, text[cut:])], text[:HEADER_CHARS]


def extract_pages(provider: Provider, pages: list[tuple[int, str]], folder: str, header: str) -> tuple[list[Extraction], int]:
    """Extract one batch, in smaller pieces if the model's context can't hold the pages or their rows."""
    try:
        ex = provider.extract(pages, folder, header)
    except OutputError:
        halves = _halves(pages)
        if halves is None:
            raise
        first, second, top = halves
        a, dropped_a = extract_pages(provider, first, folder, header)
        b, dropped_b = extract_pages(provider, second, folder, f"{header}\n{top}" if top and top not in header else header)
        return a + b, dropped_a + dropped_b
    ex.line_items, dropped = check_items(ex.line_items, pages)
    numbers = {n for n, _ in pages}
    for p in ex.products:
        if p.page not in numbers:
            p.page = pages[0][0] if len(pages) == 1 else None
    return [ex], dropped


def process_file(path: Path, name: str, folder: str, provider: Provider, settings: Settings,
                 progress: Callable[[str], None] = lambda m: None) -> tuple[DocContent, int, bool, str | None]:
    """Returns (content, page count, scanned, note)."""
    pages = read_pages(path)
    if is_scanned(pages):
        return DocContent(supplier=None), len(pages), True, None
    numbered = [(i + 1, t) for i, t in enumerate(pages) if t.strip()]
    step = settings.pages_per_extraction
    top = f"File name: {name}\n{numbered[0][1].strip()[:HEADER_CHARS]}"
    parts: list[Extraction] = []
    dropped = in_a_row = 0
    skipped: list[int] = []
    for i in range(0, len(numbered), step):
        if len(numbered) > step:
            progress(f"  {name}: page {numbered[i][0]} of {len(pages)}")
        batch = numbered[i:i + step]
        try:
            got, bad = extract_pages(provider, batch, folder, top if i else f"File name: {name}")
        except ProviderUnavailable:
            raise
        except ProviderError as exc:      # one bad page must not cost the hundreds that worked
            in_a_row += 1
            skipped += [n for n, _ in batch]
            reason = exc
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise
            continue
        in_a_row = 0
        parts += got
        dropped += bad
    if not parts:
        raise reason
    ex = merge_extractions(parts)
    notes = []
    if skipped:
        notes.append(f"{INCOMPLETE} {', '.join(map(str, skipped))} ({reason}); their text is searchable. "
                     "Try again with sync --retry-failed")
    if ex.supplier_name:
        printed = _squash(supplier_key(" ".join([Path(name).stem, *pages])))
        if _squash(supplier_key(ex.supplier_name)) not in printed:
            notes.append(f"supplier {ex.supplier_name!r} ignored: that name is not in the document")
            ex.supplier_name = None
    if dropped:
        notes.append(f"{dropped} extracted price row(s) left out: not found as printed on the page")
    if blank := pages_without_text(pages):
        shown = ", ".join(map(str, blank[:10])) + (", ..." if len(blank) > 10 else "")
        notes.append(f"{len(blank)} of {len(pages)} pages have no text (scanned or blank): {shown}")
    chunks = chunk_pages(pages, settings.chunk_chars, settings.chunk_overlap)
    title = " - ".join(filter(None, (ex.supplier_name, Path(name).stem.replace("_", " "))))
    embeddings = provider.embed_documents([t for _, t in chunks], title) if chunks else None
    content = DocContent(
        supplier=ex.supplier_name,
        products=[{"name": p.name, "category": p.category, "specs": [s.model_dump() for s in p.specs],
                   "highlights": p.highlights, "page": p.page} for p in ex.products if p.name.strip()],
        line_items=[it.model_dump() for it in ex.line_items],
        chunks=chunks, embeddings=embeddings)
    return content, len(pages), False, "; ".join(notes) or None


def sync(store: Store, provider: Provider, source: Source, settings: Settings, *,
         retry_failed: bool = False, allow_empty: bool = False, limit: int | None = None,
         progress: Callable[[str], None] = lambda m: None) -> SyncReport:
    store.check_embedding_model(provider.embedding_id)
    report = SyncReport()
    files_dir = settings.files_dir / hashlib.sha1(source.name.encode()).hexdigest()[:10]
    files_dir.mkdir(parents=True, exist_ok=True)

    remote: dict[str, RemoteFile] = {f.source_id: f for f in source.list()}

    known = store.documents(source.name)
    if known and not remote and not allow_empty:
        # an unmounted share or a Drive folder that is no longer shared also lists as empty
        raise EmptySource(f"{source.name} lists no PDFs, but {len(known)} of its documents are indexed. Nothing was "
                          "removed. If they really are gone, run sync with --allow-empty.")

    # deletions: gone from the source means gone from answers
    for doc in known:
        if doc["source_id"] not in remote:
            store.delete_document(doc["id"])
            if doc["local_path"]:
                Path(doc["local_path"]).unlink(missing_ok=True)
            report.removed.append(doc["name"])
            progress(f"removed {doc['name']}")
    store.prune_suppliers()

    processed = 0
    checked = False
    for sid, rf in remote.items():
        doc = store.get_document(source.name, sid)
        redo = bool(retry_failed and doc and (doc["note"] or "").startswith(INCOMPLETE))
        if doc and not redo and doc["modified"] == rf.modified and doc["status"] in ("ok", "needs_ocr"):
            report.unchanged.append(rf.name)
            continue
        same_failed = bool(doc and doc["error"] and doc["failed_modified"] == rf.modified)
        if same_failed and doc["attempts"] >= settings.max_attempts and not retry_failed:
            report.skipped_failed.append(rf.name)
            continue
        if limit is not None and processed >= limit:
            break
        processed += 1
        if not checked:
            provider.check()
            checked = True

        local = files_dir / f"{hashlib.sha1(sid.encode()).hexdigest()[:16]}.pdf"
        doc_id = store.upsert_document(source.name, sid, name=rf.name, folder=rf.folder)
        attempts = (doc["attempts"] if same_failed else 0) + 1
        try:
            progress(f"processing {rf.name}")
            tmp = local.with_suffix(".part")
            rf.fetch(tmp)
            os.replace(tmp, local)
            digest = sha256(local)
            if doc and not redo and doc["sha256"] == digest and doc["status"] in ("ok", "needs_ocr"):
                store.upsert_document(source.name, sid, modified=rf.modified, local_path=str(local), error=None,
                                      failed_modified=None, attempts=0)
                report.unchanged.append(rf.name)      # touched but identical bytes: nothing to redo
                continue
            content, pages, scanned, note = process_file(local, rf.name, rf.folder, provider, settings, progress)
            status = "needs_ocr" if scanned else "ok"
            store.replace_content(doc_id, content, provider.embedding_id, modified=rf.modified, sha256=digest, local_path=str(local),
                                  status=status, error=None, failed_modified=None, attempts=0, pages=pages,
                                  ingested_at=now(), note=note)
            if note:
                report.notes[rf.name] = note
            had_content = bool(doc and doc["status"] in ("ok", "needs_ocr"))
            (report.needs_ocr if scanned else (report.updated if had_content else report.added)).append(rf.name)
        except (ProviderUnavailable, EmbeddingMismatch):
            # server down, model missing or changed: every document would fail the same way and use up its retries
            store.prune_suppliers()
            raise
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
