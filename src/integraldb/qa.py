"""Answering questions.

Two kinds of evidence, retrieved separately:
- **Price-list rows** come from SQL, not from text search over chunks. Price questions ("cheapest",
  "price of", "MOQ") are answered from the rows that match the item best, sorted by price when asked,
  so the model never has to find a number inside a wall of text. The same rows are shown to the user
  as a table straight from the database.
- **Text chunks** come from hybrid search: vector similarity (meaning) fused with SQLite FTS5 keyword
  ranking (exact part numbers and model codes), by reciprocal rank fusion.

Everything given to the model is numbered [S1..Sn]. Citations in the answer are checked against that
list; an answer with no valid citation is flagged as ungrounded rather than shown as fact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .providers import Provider
from .store import Store

STOP = set("""a an the of for to in on at by from with and or is are was were be what which who whom whose
how much many does do did can could would should please me my our we i you it its this that these those
any all list show tell give find get about per each than then there their them they has have had""".split())
PRICE_WORDS = {"price", "prices", "cost", "costs", "cheapest", "cheaper", "lowest", "lower", "least",
               "expensive", "priciest", "highest", "rate", "rates", "quote", "quoted", "moq", "minimum",
               "order", "quantity", "sell", "sells", "supplier", "suppliers", "buy", "inr", "eur", "usd"}
CHEAP = {"cheapest", "cheaper", "lowest", "least", "lower"}
DEAR = {"expensive", "priciest", "highest", "dearest"}
TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
CITE = re.compile(r"\[S(\d+)\]")
NOT_FOUND = "not found in the indexed documents"


@dataclass
class Source:
    label: str
    kind: str          # "item" | "chunk"
    file: str
    page: int | None
    text: str
    supplier: str | None = None


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source]
    cited: list[Source]
    items: list[dict]
    grounded: bool
    invalid_citations: list[str] = field(default_factory=list)
    found: bool = True
    price_note: str | None = None


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def _fts_query(words: list[str]) -> str | None:
    words = [w for w in dict.fromkeys(words) if w not in STOP]
    return " OR ".join(f'"{w}"' for w in words) if words else None


# ---------------- price-list rows ----------------


def find_items(store: Store, question: str, limit: int = 12) -> list[dict]:
    words = tokens(question)
    # a supplier is "mentioned" if its whole normalised name is in the question, or its first word is
    # (and that word isn't also a product word, e.g. "Bolt Brothers" vs "hex bolt")
    qset, vocab = set(words), None
    mentioned = []
    for s in store.suppliers():
        key = s["key"].split()
        if not key:
            continue
        if all(k in qset for k in key):
            mentioned.append(s["id"])
        elif key[0] in qset and len(key[0]) > 2:
            vocab = vocab if vocab is not None else store.item_vocabulary()
            if key[0] not in vocab:
                mentioned.append(s["id"])
    supplier_words = {w for s in store.suppliers() if s["id"] in mentioned for w in s["key"].split()}
    content = [w for w in words if w not in STOP and w not in PRICE_WORDS and w not in supplier_words]
    q = _fts_query(content)
    if not q:
        return []
    hits = store.fts("items_fts", q, 300)
    rows = store.item_rows(i for i, _ in hits)
    if mentioned:
        rows = [r for r in rows if r["supplier_id"] in mentioned]
    if not rows:
        return []
    # keep only the rows that match the asked-for item best (all of "m8 x 30 hex bolt", not just "bolt")
    cset = set(content)
    for r in rows:
        r["_coverage"] = len(cset & set(tokens(f"{r['sku'] or ''} {r['description']}")))
    best = max(r["_coverage"] for r in rows)
    rows = [r for r in rows if r["_coverage"] == best and best > 0]
    if qset & (CHEAP | DEAR):
        # prices are only ranked within one currency and pricing unit: EUR 0.14 is not "cheaper"
        # than INR 11.20, and INR 250 per box of 100 is not dearer than INR 3 per piece
        groups: dict[tuple, int] = {}
        for r in rows:
            groups[price_group(r)] = groups.get(price_group(r), 0) + 1
        order = {g: i for i, g in enumerate(sorted(groups, key=lambda g: (-groups[g], g)))}
        sign = 1 if qset & CHEAP else -1
        rows.sort(key=lambda r: (order[price_group(r)], r["price"] is None, sign * (r["price"] or 0)))
    return rows[:limit]


def price_group(r: dict) -> tuple[str, str]:
    return ((r.get("currency") or "?").upper(), (r.get("unit") or "?").strip().lower())


def comparable(rows: list[dict]) -> bool:
    return len({price_group(r) for r in rows if r.get("price") is not None}) <= 1


# ---------------- text chunks ----------------


def search_chunks(store: Store, provider: Provider, question: str, k: int = 6, pool: int = 30) -> list[dict]:
    ids, mat = store.vectors()
    ranked: list[list[int]] = []
    sim_of: dict[int, float] = {}
    if len(ids):
        qv = provider.embed([question])[0]
        sims = mat @ qv
        top = np.argsort(-sims)[:pool]
        ranked.append([int(ids[i]) for i in top if sims[i] > 0])
        sim_of = {int(ids[i]): float(sims[i]) for i in top}
    q = _fts_query(tokens(question))
    if q:
        ranked.append([i for i, _ in store.fts("chunks_fts", q, pool)])
    score: dict[int, float] = {}
    for lst in ranked:
        for rank, cid in enumerate(lst):
            score[cid] = score.get(cid, 0.0) + 1.0 / (60 + rank)     # reciprocal rank fusion
    rows = store.chunk_rows(sorted(score, key=score.get, reverse=True)[:pool])
    # relevance floor: a chunk must share a content word with the question, or be very close in
    # meaning. Without this, "nothing relevant" still returns the nearest junk and invites a guess.
    content = {w for w in tokens(question) if w not in STOP and w not in PRICE_WORDS}
    floor = getattr(provider, "min_similarity", 0.5)
    keep = [c for c in sorted(rows, key=lambda c: score[c], reverse=True)
            if content & set(tokens(rows[c]["text"])) or sim_of.get(c, 0.0) >= floor]
    return [dict(rows[c], score=score[c]) for c in keep[:k]]


# ---------------- answer ----------------


def _fmt_price(r: dict) -> str:
    if r["price"] is None:
        return "price not stated"
    return f"{r['price']:,.2f} {r['currency'] or ''} per {r['unit'] or 'unit'}".replace("  ", " ")


def ask(store: Store, provider: Provider, question: str, k: int = 6) -> Answer:
    question = question.strip()
    items = find_items(store, question)
    chunks = search_chunks(store, provider, question, k=k)
    sources: list[Source] = []
    for r in items:
        moq = f", min. order {r['min_qty']:g}" if r["min_qty"] else ""
        text = f"{r['supplier'] or 'unknown supplier'} | {r['sku'] or '-'} | {r['description']} | {_fmt_price(r)}{moq}"
        sources.append(Source(f"S{len(sources) + 1}", "item", r["file"], r["page"], text, r["supplier"]))
    for c in chunks:
        sources.append(Source(f"S{len(sources) + 1}", "chunk", c["file"], c["page"], c["text"]))
    if not sources:
        return Answer(question, "Not found in the indexed documents.", [], [], [], grounded=True, found=False)

    price_note = None
    if items and not comparable(items):
        groups = sorted({" per ".join(price_group(r)) for r in items if r["price"] is not None})
        price_note = ("These prices are in different currencies or pricing units (" + "; ".join(groups) +
                      ") and can't be ranked against each other directly.")
    context = ("NOTE: " + price_note + " Only compare prices within the same currency and unit.\n"
               if price_note else "") + "\n".join(
        f"[{s.label}] ({s.file}, p.{s.page or '?'}) {s.text if s.kind == 'item' else s.text.replace(chr(10), ' ')}"
        for s in sources)
    text = provider.answer(question, context)
    labels = {s.label: s for s in sources}
    cited_labels = [f"S{n}" for n in dict.fromkeys(CITE.findall(text))]
    invalid = [l for l in cited_labels if l not in labels]
    cited = [labels[l] for l in cited_labels if l in labels]
    found = NOT_FOUND not in text.lower()
    grounded = bool(cited) or not found
    return Answer(question, text, sources, cited, items, grounded=grounded and not invalid,
                  invalid_citations=invalid, found=found, price_note=price_note)
