"""PDF text per page (pages are kept so every answer can cite a page), chunking, scanned-PDF detection."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from pypdf import PdfReader

from .text import estimate_tokens

logging.getLogger("pypdf").setLevel(logging.ERROR)

MIN_CHARS_PER_PAGE = 25   # a page with less text than this is a scanned image (or blank)
MAX_CHUNK_TOKENS = 1800   # local embedding models take about 2048 tokens and refuse more


class PdfError(RuntimeError):
    pass


def read_pages(path: Path) -> list[str]:
    """pypdf, not pdfplumber: on a real 89 MB / 382-page supplier catalogue pdfplumber passed 3 GB of
    memory (and was killed); pypdf read it in under a minute at ~320 MB."""
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            reader.decrypt("")       # many supplier PDFs are "encrypted" with an empty password
        return [_clean(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:  # corrupt, password-protected, not a PDF
        raise PdfError(f"could not read PDF: {type(exc).__name__}: {exc}") from exc


def _clean(text: str) -> str:
    """PDF fonts can decode to NULs and lone surrogates, which neither SQLite nor JSON accepts."""
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")


def pages_without_text(pages: list[str]) -> list[int]:
    return [i for i, p in enumerate(pages, start=1) if len(p.strip()) < MIN_CHARS_PER_PAGE]


def is_scanned(pages: list[str]) -> bool:
    """No page has a usable text layer. (An average over the pages would hide, or discard, a mixed document.)"""
    return len(pages_without_text(pages)) == len(pages)


def _line_start(text: str, pos: int, end: int) -> int:
    """The first line start (or, in a long line, word start) in text[pos:end]; ``end`` if there is none."""
    if text[pos - 1] == "\n":
        return pos
    for sep in ("\n", " "):
        at = text.find(sep, pos, end)
        if at >= 0:
            return at + 1
    return end


def chunk_pages(pages: list[str], size: int, overlap: int) -> list[tuple[int, str]]:
    """Chunks never span pages, so a citation points at one page. They start and end at line (or at
    least word) boundaries, overlap included: half a price row would read as a wrong price."""
    out: list[tuple[int, str]] = []
    for pno, text in enumerate(pages, start=1):
        text = text.strip()
        start = 0
        while start < len(text):
            end = min(len(text), start + size)
            while end - start > 100 and estimate_tokens(text[start:end]) > MAX_CHUNK_TOKENS:
                end = start + (end - start) // 2
            if end < len(text):
                half = start + (end - start) // 2
                cuts = (text.rfind(sep, half, end + 1) for sep in ("\n", " "))
                end = next((c for c in cuts if c > start), end)
            piece = text[start:end].strip()
            if piece:
                out.append((pno, piece))
            if end >= len(text):
                break
            back = max(end - overlap, start + 1)
            start = _line_start(text, back, end)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
