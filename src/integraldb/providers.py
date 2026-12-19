"""LLM providers: OpenAI for real use, and a deterministic offline fake for tests and the free demo.

The fake is a test double, not a model: it parses the synthetic demo documents with regular
expressions and embeds with hashed bag-of-words. It proves the plumbing (sync, storage, search,
citations), not extraction or answer quality. Quality is measured with `integraldb eval --provider openai`.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

from .config import Settings

# ---------------- extraction schema (also the structured-output schema sent to OpenAI) ----------------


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


EXTRACTION_INSTRUCTIONS = """You extract procurement data from supplier documents.
- Every priced row in a price list or quotation is one line_item. Copy SKUs and prices exactly as printed;
  never convert currencies or compute prices. Use null when a value is not printed.
- Products are items described with specifications (spec sheets, catalogues): put each specification
  as name/value pairs, values with units as printed.
- Pages are marked "=== PAGE n ===". Set page to the page the row or product appears on.
- supplier_name is the company issuing the document, not the customer.
Only use what is in the text."""

ANSWER_INSTRUCTIONS = """You are a sourcing assistant answering from a supplier knowledge base.
Use ONLY the numbered sources given. After every fact, cite its source like [S3]. Quote prices, units,
currencies and part numbers exactly; never convert currencies or invent prices. If the sources do not
answer the question, say "Not found in the indexed documents." and stop. When comparing suppliers, say
which source each price comes from. Be brief."""


class ExtractionError(RuntimeError):
    pass


class Provider(Protocol):
    name: str
    embedding_id: str

    def extract(self, pages: list[tuple[int, str]], folder_hint: str) -> Extraction: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def answer(self, question: str, context: str) -> str: ...


def _paged_text(pages: list[tuple[int, str]]) -> str:
    return "\n".join(f"=== PAGE {n} ===\n{t}" for n, t in pages)


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.where(norms == 0, 1, norms)).astype(np.float32)


# ---------------- OpenAI ----------------


class OpenAIProvider:
    name = "openai"
    EMBED_BATCH = 96
    min_similarity = 0.55     # cosine; only used for chunks sharing no word with the question

    def __init__(self, settings: Settings, client=None) -> None:
        if client is None:
            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is not set (or use INTEGRALDB_PROVIDER=fake for the offline demo)")
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key, max_retries=4, timeout=180)
        self.client = client
        self.model = settings.generation_model
        self.embedding_model = settings.embedding_model
        self.embedding_id = f"openai:{settings.embedding_model}"

    def extract(self, pages: list[tuple[int, str]], folder_hint: str) -> Extraction:
        resp = self.client.responses.parse(
            model=self.model,
            instructions=EXTRACTION_INSTRUCTIONS,
            input=f"Document folder: {folder_hint or 'unknown'}\n\n{_paged_text(pages)}",
            text_format=Extraction,
        )
        parsed = getattr(resp, "output_parsed", None)
        if parsed is None:
            detail = getattr(resp, "incomplete_details", None) or getattr(resp, "status", "no parsed output")
            raise ExtractionError(f"model returned no structured output ({detail})")
        return parsed

    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.EMBED_BATCH):    # one request per batch, not per chunk
            resp = self.client.embeddings.create(model=self.embedding_model, input=texts[i:i + self.EMBED_BATCH])
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return _normalise(np.asarray(out, dtype=np.float32)) if out else np.zeros((0, 1), np.float32)

    def answer(self, question: str, context: str) -> str:
        resp = self.client.responses.create(
            model=self.model, instructions=ANSWER_INSTRUCTIONS,
            input=f"Question: {question}\n\nSources:\n{context}")
        return (getattr(resp, "output_text", "") or "").strip()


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

    def extract(self, pages: list[tuple[int, str]], folder_hint: str) -> Extraction:
        self.calls["extract"] += 1
        text = _paged_text(pages)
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

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls["embed"] += 1
        mat = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in TOKEN.findall(t.lower()):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little")
                mat[i, h % self.DIM] += 1.0
        return _normalise(np.log1p(mat))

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
    if name == "openai":
        return OpenAIProvider(settings)
    raise ValueError(f"unknown provider {name!r}")
