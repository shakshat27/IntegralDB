"""What the app needs from a model, and a deterministic offline fake for tests and the demo.
The real provider is a local Ollama server (ollama.py).

The fake is a test double, not a model: it parses the synthetic demo documents with regular
expressions and embeds with hashed bag-of-words. It proves the plumbing (sync, storage, search,
citations), not extraction or answer quality. Quality is measured with `integraldb eval --provider ollama`.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

from .config import Settings

# ---------------- extraction schema (also the JSON schema the model must follow) ------------


class Spec(BaseModel):
    name: str
    value: str


class Product(BaseModel):
    name: str
    category: str | None
    specs: list[Spec]
    highlights: list[str]
    page: int | None = Field(description="page number the product is described on")


class LineItem(BaseModel):
    sku: str | None = Field(description="supplier part number / item code, exactly as printed")
    description: str
    price: float | None = Field(description="unit price as printed, no currency conversion")
    currency: str | None = Field(description="ISO code, e.g. INR, EUR, USD")
    unit: str | None = Field(description="pricing unit, e.g. piece, box of 100, metre")
    min_qty: float | None = Field(description="minimum order quantity if stated")
    page: int | None


class Extraction(BaseModel):
    supplier_name: str | None
    document_type: Literal["price_list", "quotation", "spec_sheet", "catalogue", "other"]
    products: list[Product]
    line_items: list[LineItem]


class ProviderError(RuntimeError):
    """The model call failed; the message says what to do about it."""


class ProviderUnavailable(ProviderError):
    """Nothing can work until the user fixes something (server down, model not pulled). Not a document's fault."""


class ExtractionError(ProviderError):
    pass


class OutputError(ExtractionError):
    """The input or the reply didn't fit, or the reply wasn't valid: a smaller piece of the document may work."""


class Provider(Protocol):
    name: str
    embedding_id: str

    min_similarity: float      # cosine; only used for chunks sharing no word with the question

    def check(self) -> None: ...      # raise ProviderUnavailable if a model can't be used, before hours of work
    def extract(self, pages: list[tuple[int, str]], folder_hint: str, header: str = "") -> Extraction: ...
    def embed_documents(self, texts: list[str], title: str = "") -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def context_budget(self, question: str) -> int | None: ...     # tokens of sources that fit; None = no limit
    def answer(self, question: str, context: str) -> str: ...


def paged_text(pages: list[tuple[int, str]]) -> str:
    return "\n".join(f"=== PAGE {n} ===\n{t}" for n, t in pages)


def normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.where(norms == 0, 1, norms)).astype(np.float32)


# ---------------- offline fake ----------------

TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
ITEM_ROW = re.compile(
    r"^(?P<sku>[A-Za-z0-9][A-Za-z0-9.\-/]{2,})\s*\|\s*(?P<desc>[^|]+?)\s*\|\s*(?P<price>[\d,]+(?:\.\d+)?)\s*\|\s*"
    r"(?P<cur>[A-Z]{3})\s*\|\s*(?P<unit>[^|]+?)\s*\|\s*(?P<moq>\d+)\s*$")


class FakeProvider:
    name = "fake"
    embedding_id = "fake:hashed-bow-512"
    DIM = 512
    min_similarity = 0.6

    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on     # tests: raise when a document contains this text
        self.calls = Counter()

    def check(self) -> None:
        pass

    def extract(self, pages: list[tuple[int, str]], folder_hint: str, header: str = "") -> Extraction:
        self.calls["extract"] += 1
        text = paged_text(pages)
        if self.fail_on and self.fail_on in text:
            raise ExtractionError("simulated provider failure")
        supplier = None
        products: list[Product] = []
        items: list[LineItem] = []
        current: Product | None = None
        for pno, page in pages:
            for raw in page.splitlines():
                line = raw.strip()
                if m := re.match(r"^Supplier:\s*(.+)$", line):
                    supplier = supplier or m.group(1).strip()
                elif m := re.match(r"^Product:\s*(.+)$", line):
                    current = Product(name=m.group(1).strip(), category=folder_hint or None, specs=[], highlights=[], page=pno)
                    products.append(current)
                elif m := ITEM_ROW.match(line):
                    items.append(LineItem(sku=m["sku"], description=m["desc"].strip(),
                                          price=float(m["price"].replace(",", "")), currency=m["cur"],
                                          unit=m["unit"].strip(), min_qty=float(m["moq"]), page=pno))
                elif current and (m := re.match(r"^([A-Za-z][A-Za-z /()\-]{1,40}):\s*(.+)$", line)):
                    current.specs.append(Spec(name=m.group(1).strip(), value=m.group(2).strip()))
        kind = "price_list" if items else ("spec_sheet" if products else "other")
        return Extraction(supplier_name=supplier, document_type=kind, products=products, line_items=items)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def context_budget(self, question: str) -> int | None:
        return None

    def embed_documents(self, texts: list[str], title: str = "") -> np.ndarray:
        self.calls["embed"] += 1
        mat = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in TOKEN.findall(t.lower()):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little")
                mat[i, h % self.DIM] += 1.0
        return normalise(np.log1p(mat))

    def answer(self, question: str, context: str) -> str:
        """Deterministic: restates the first sources with their citations (no reasoning)."""
        self.calls["answer"] += 1
        note = next((ln for ln in context.splitlines() if ln.startswith("NOTE: ")), None)
        lines = [ln for ln in context.splitlines() if ln.startswith("[S")][:3]
        if not lines:
            return "Not found in the indexed documents."
        out = "\n".join(f"- {ln.split('] ', 1)[1]} {ln.split(' ', 1)[0]}" for ln in lines)
        return f"{note[6:]}\n{out}" if note else out


def make_provider(settings: Settings, name: str | None = None) -> Provider:
    name = name or settings.provider
    if name == "fake":
        return FakeProvider()
    if name == "ollama":
        from .ollama import OllamaProvider

        return OllamaProvider(settings)
    raise ValueError(f"unknown provider {name!r}: use ollama or fake")
