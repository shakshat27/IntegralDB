"""PDF text per page (pages are kept so every answer can cite a page), chunking, scanned-PDF detection."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

MIN_CHARS_PER_PAGE = 25   # below this on average, the PDF is (mostly) scanned images


class PdfError(RuntimeError):
    pass


def read_pages(path: Path) -> list[str]:
    """pypdf, not pdfplumber: on a real 89 MB / 382-page supplier catalogue pdfplumber passed 3 GB of
    memory (and was killed); pypdf read it in under a minute at ~320 MB."""
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            reader.decrypt("")       # many supplier PDFs are "encrypted" with an empty password
        return [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:  # corrupt, password-protected, not a PDF
        raise PdfError(f"could not read PDF: {type(exc).__name__}: {exc}") from exc


def is_scanned(pages: list[str]) -> bool:
    if not pages:
        return True
    return sum(len(p.strip()) for p in pages) < MIN_CHARS_PER_PAGE * len(pages)


def chunk_pages(pages: list[str], size: int, overlap: int) -> list[tuple[int, str]]:
    """Chunks never span pages, so a citation points at one page. Breaks prefer line ends."""
    out: list[tuple[int, str]] = []
    for pno, text in enumerate(pages, start=1):
        text = text.strip()
        start = 0
        while start < len(text):
            end = min(len(text), start + size)
            if end < len(text):
                nl = text.rfind("\n", start + size // 2, end)
                if nl > start:
                    end = nl
            piece = text[start:end].strip()
            if piece:
                out.append((pno, piece))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
