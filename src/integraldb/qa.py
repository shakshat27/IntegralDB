"""Answering questions.

Two kinds of evidence, retrieved separately:
- **Price-list rows** come from SQL, not from text search over chunks. Price questions ("cheapest",
  "price of", "MOQ") are answered from the rows that match the item best, sorted by price when asked,
  so the model never has to find a number inside a wall of text. The same rows are shown to the user
  as a table. (A model extracted them from the PDF; ingestion kept only prices printed on the cited page.)
- **Text chunks** come from hybrid search: vector similarity (meaning) fused with SQLite FTS5 keyword
  ranking (exact part numbers and model codes), by reciprocal rank fusion.

Everything given to the model is numbered [S1..Sn]. The answer is checked against that list: a citation
that doesn't exist, a claim with no citation, or a number that isn't in the cited source marks the answer
as ungrounded rather than letting it pass as fact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .providers import Provider
from .store import EmbeddingMismatch, Store
from .text import covered, estimate_tokens, fts_query, match_keys, number_values, tokens

STOP = set("""a an the of for to in on at by from with and or is are was were be what which who whom whose
how much many does do did can could would should please me my our we i you it its this that these those
any all list show tell give find get about per each than then there their them they has have had need want
use used offer offers available""".split())
PRICE_WORDS = {"price", "prices", "cost", "costs", "cheapest", "cheaper", "lowest", "lower", "least",
               "expensive", "priciest", "highest", "rate", "rates", "quote", "quoted", "moq", "minimum",
               "order", "quantity", "sell", "sells", "supplier", "suppliers", "buy", "inr", "eur", "usd"}
CHEAP = {"cheapest", "cheaper", "lowest", "least", "lower"}
DEAR = {"expensive", "priciest", "highest", "dearest"}
CITE = re.compile(r"\[\s*S?\d+(?:\s*(?:,|;|&|and)\s*S?\d+)*\s*\]", re.IGNORECASE)     # [S1], [s1, S2], [1]
PAGE_REF = re.compile(r"\b(?:p\.|pages?)\s*(\d+)", re.IGNORECASE)
QUANTITY = re.compile(r"\b\d+(?=\s*(?:pcs|pc|pieces?|units?|nos|metres?|meters?|kg|boxes|packs?)\b)", re.IGNORECASE)
CURRENCIES = {"₹": "INR", "RS": "INR", "RS.": "INR", "€": "EUR", "EURO": "EUR", "US$": "USD", "£": "GBP"}
PIECE = {"piece", "pieces", "pc", "pcs", "pce", "each", "ea", "no", "nos", "unit", "1 piece", "1 pc", "stk", "stück"}
NOT_FOUND = "not found in the indexed documents"
NOT_FOUND_TEXT = "Not found in the indexed documents."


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
    unsupported: list[str] = field(default_factory=list)     # numbers in the answer that no cited source has

    @property
    def warning(self) -> str | None:
        """Why the answer shouldn't be relied on as it is, in words for the user."""
        if self.grounded:
            return None
        why = []
        if self.invalid_citations:
            why.append(f"it cites sources that don't exist ({', '.join(self.invalid_citations)})")
        if self.unsupported:
            why.append(f"these numbers are not in the sources it cites: {', '.join(self.unsupported)}")
        if not self.cited:
            why.append("it cites no source")
        return "Check the sources before relying on this answer: " + "; ".join(why) + "."


# ---------------- price-list rows ----------------


@dataclass
class ItemMatch:
    rows: list[dict]               # the best matches, at most ``limit``
    total: int = 0                 # how many matched as well as these
    note: str | None = None        # what the user must know to read the prices correctly
    ranked: bool = False


def _mentioned_suppliers(store: Store, words: set[str]) -> list[dict]:
    """A supplier is "mentioned" if its whole normalised name is in the question, or its first word is
    (and that word isn't also a product word, e.g. "Bolt Brothers" vs "hex bolt")."""
    out, vocab = [], None
    for s in store.suppliers():
        key = s["key"].split()
        if key and all(k in words for k in key):
            out.append(s)
        elif key and key[0] in words and len(key[0]) > 2:
            vocab = vocab if vocab is not None else store.item_vocabulary()
            if key[0] not in vocab:
                out.append(s)
    return out


def match_items(store: Store, question: str, limit: int = 12) -> ItemMatch:
    words = tokens(question)
    qset = set(words)
    suppliers = _mentioned_suppliers(store, match_keys(question))
    supplier_ids = {s["id"] for s in suppliers}
    skip = STOP | PRICE_WORDS | {w for s in suppliers for w in s["key"].split()}
    content = [w for w in words if w not in skip and not (len(w) == 1 and w.isalpha())]
    notes: list[str] = []
    if content:
        query = fts_query(question, skip)
        rows = store.item_rows(query) if query else []
    elif suppliers:
        rows = store.item_rows()                 # "what does Acme sell?"
    else:
        return ItemMatch([])
    if suppliers:
        rows = [r for r in rows if r["supplier_id"] in supplier_ids]
    if content and rows:
        # keep only the rows that match the asked-for item best (all of "m8 x 30 hex bolt", not just "bolt")
        hits = [covered(content, match_keys(f"{r['sku'] or ''} {r['description']}")) for r in rows]
        # sizes and part numbers are not optional: an M8 bolt is no answer to a question about M12. A plain
        # number can also be a quantity, so a missing one is only pointed out.
        codes = {w for w in content if any(c.isdigit() for c in w) and not w.isdigit()}
        codes |= _dimension_numbers(question)
        full = [(r, h) for r, h in zip(rows, hits) if codes <= h]
        if not full:
            if not qset & PRICE_WORDS:       # a question about specs, which price rows don't answer anyway
                return ItemMatch([])
            return ItemMatch([], note=f"No price row matches all of: {', '.join(sorted(codes))}.")
        best = max(len(h) for _, h in full)
        rows = [r for r, h in full if len(h) == best > 0]
        found = set().union(*(h for _, h in full if len(h) == best))
        quantities = set(QUANTITY.findall(question))
        if other := sorted(w for w in content if w.isdigit() and w not in found and w not in quantities):
            notes.append(f"No price row mentions {', '.join(other)}; these are the closest rows and may be other items.")
    if not rows:
        return ItemMatch([])

    # prices are only ranked within one currency and pricing unit: EUR 0.14 is not "cheaper"
    # than INR 11.20, and INR 250 per box of 100 is not dearer than INR 3 per piece
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault(price_group(r), []).append(r)
    ordered = sorted(groups, key=lambda g: (-len(groups[g]), g))
    ranked = bool(qset & (CHEAP | DEAR))
    if ranked:
        sign = 1 if qset & CHEAP else -1
        for g in groups.values():
            g.sort(key=lambda r: (r["price"] is None, sign * (r["price"] or 0)))
    # every group keeps a share of the places, so the only EUR quote isn't cut off by many INR rows
    shown = {g: 0 for g in ordered}
    while sum(shown.values()) < min(limit, len(rows)):
        for g in ordered:
            if shown[g] < len(groups[g]) and sum(shown.values()) < limit:
                shown[g] += 1
    if ranked:
        picked = [r for g in ordered for r in groups[g][:shown[g]]]
    else:
        ids = {r["id"] for g in ordered for r in groups[g][:shown[g]]}
        picked = [r for r in rows if r["id"] in ids]
    if not comparable(rows):
        names = sorted({" per ".join(price_group(r)) for r in rows if r["price"] is not None})
        notes.insert(0, "These prices are in different currencies or pricing units (" + "; ".join(names) +
                     ") and can't be ranked against each other directly.")
    if len(picked) < len(rows):
        notes.append(f"Showing {len(picked)} of {len(rows)} matching rows.")
    return ItemMatch(picked, len(rows), " ".join(notes) or None, ranked)


def _dimension_numbers(question: str) -> set[str]:
    """The numbers of "8 x 30" in a question: with an x between them they are a size, not a quantity."""
    words = tokens(question)
    out = set()
    for i, w in enumerate(words):
        if w == "x" and 0 < i < len(words) - 1 and words[i - 1][-1].isdigit() and words[i + 1][0].isdigit():
            out |= {words[i - 1], words[i + 1]}
    return out


def find_items(store: Store, question: str, limit: int = 12) -> list[dict]:
    return match_items(store, question, limit).rows


def price_group(r: dict) -> tuple[str, str]:
    """Currency and pricing unit in one spelling, so "Rs./pcs" and "INR/piece" are compared with each other."""
    cur = (r.get("currency") or "?").strip().upper()
    unit = (r.get("unit") or "?").strip().lower().removeprefix("per ").rstrip(".")
    return CURRENCIES.get(cur, cur), "piece" if unit in PIECE else unit


def comparable(rows: list[dict]) -> bool:
    return len({price_group(r) for r in rows if r.get("price") is not None}) <= 1


# ---------------- text chunks ----------------


def search_chunks(store: Store, provider: Provider, question: str, k: int = 6, pool: int = 30) -> list[dict]:
    store.check_embedding_model(provider.embedding_id)     # other vectors would give a ranking that means nothing
    ids, mat = store.vectors()
    ranked: list[list[int]] = []
    sim_of: dict[int, float] = {}
    if len(ids):
        qv = provider.embed_query(question)
        if len(qv) != mat.shape[1]:
            raise EmbeddingMismatch(f"{provider.embedding_id!r} returns {len(qv)} dimensions but the index has "
                                    f"{mat.shape[1]}: the model changed under the same name. Run `integraldb reindex`.")
        sims = mat @ qv
        top = np.argsort(-sims)[:pool]
        ranked.append([int(ids[i]) for i in top if sims[i] > 0])
        sim_of = {int(ids[i]): float(sims[i]) for i in top}
    q = fts_query(question, STOP)
    if q:
        ranked.append([i for i, _ in store.fts("chunks_fts", q, pool)])
    score: dict[int, float] = {}
    for lst in ranked:
        for rank, cid in enumerate(lst):
            score[cid] = score.get(cid, 0.0) + 1.0 / (60 + rank)     # reciprocal rank fusion
    rows = store.chunk_rows(sorted(score, key=score.get, reverse=True)[:pool])
    # relevance floor: a chunk must share a content word with the question, or be very close in
    # meaning. Without this, "nothing relevant" still returns the nearest junk and invites a guess.
    content = [w for w in tokens(question) if w not in STOP and w not in PRICE_WORDS and len(w) > 1 and not w.isdigit()]
    content = content or [w for w in tokens(question) if w.isdigit()]
    keep = [c for c in sorted(rows, key=lambda c: score[c], reverse=True)
            if covered(content, match_keys(rows[c]["text"])) or sim_of.get(c, 0.0) >= provider.min_similarity]
    return [dict(rows[c], score=score[c]) for c in keep[:k]]


# ---------------- answer ----------------


def _fmt_price(r: dict) -> str:
    if r["price"] is None:
        return "price not stated"
    return f"{r['price']:,.2f} {r['currency'] or ''} per {r['unit'] or 'unit'}".replace("  ", " ")


def _source_line(s: Source) -> str:
    """One source as one line of the prompt. Its text can't start a line, so it can't pose as another source."""
    where = f"{s.file}, p.{s.page or '?'}" + (f", supplier {s.supplier}" if s.kind == "chunk" and s.supplier else "")
    return f"[{s.label}] ({where}) {' '.join(s.text.split())}"


def _citations(text: str) -> list[str]:
    return list(dict.fromkeys(f"S{int(n)}" for group in CITE.findall(text) for n in re.findall(r"\d+", group)))


def _unsupported_numbers(text: str, labels: dict[str, Source], given: str) -> list[str]:
    """Numbers the answer states that are in none of the sources cited on the same line (the model misread,
    calculated or invented them). Numbers from the question or our own notes are not claims."""
    known = number_values(given)
    out: dict[str, None] = {}
    for line in text.splitlines():
        used = [labels[c] for c in _citations(line) if c in labels]
        cited = known.union(*(number_values(f"{s.file} {s.text}") for s in used))
        claim = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", CITE.sub(" ", line))
        pages = {str(s.page) for s in used}
        claim = PAGE_REF.sub(lambda m: " " if m[1] in pages else m[0], claim)      # "p.3" of a cited source
        for tok in re.findall(r"\d+(?:[.,]\d+)*", claim):
            if not number_values(tok) & cited:
                out[tok] = None
    return list(out)


def ask(store: Store, provider: Provider, question: str, k: int = 6) -> Answer:
    question = question.strip()
    match = match_items(store, question)
    items = match.rows
    chunks = search_chunks(store, provider, question, k=k)
    sources: list[Source] = []
    for r in items:
        moq = f", min. order {r['min_qty']:g}" if r["min_qty"] else ""
        text = f"{r['supplier'] or 'unknown supplier'} | {r['sku'] or '-'} | {r['description']} | {_fmt_price(r)}{moq}"
        sources.append(Source(f"S{len(sources) + 1}", "item", r["file"], r["page"], text, r["supplier"]))
    for c in chunks:
        sources.append(Source(f"S{len(sources) + 1}", "chunk", c["file"], c["page"], c["text"], c["supplier"]))
    if not sources:
        return Answer(question, NOT_FOUND_TEXT, [], [], [], grounded=True, found=False, price_note=match.note)

    notes = []
    if match.note:
        notes.append(f"NOTE: {match.note}" + ("" if comparable(items) else " Only compare prices within the same currency and unit."))
    if match.ranked and items:
        first = "cheapest" if set(tokens(question)) & CHEAP else "most expensive"
        notes.append(f"HINT: price rows are sorted {first} first within each currency and unit.")
    # drop the lowest-ranked text rather than let the model's context overflow
    budget = provider.context_budget(question)
    if budget is not None:
        left = budget - estimate_tokens("\n".join(notes))
        for n, s in enumerate(sources):
            left -= estimate_tokens(_source_line(s)) + 1
            if left < 0:
                sources = sources[:max(n, 1)]
                break
    text = provider.answer(question, "\n".join(notes + [_source_line(s) for s in sources]))

    labels = {s.label: s for s in sources}
    cited_labels = _citations(text)
    invalid = [c for c in cited_labels if c not in labels]
    cited = [labels[c] for c in cited_labels if c in labels]
    # exactly "not found": the phrase inside a longer reply doesn't excuse the rest from needing sources
    found = text.strip().rstrip(".").lower() != NOT_FOUND
    unsupported = _unsupported_numbers(text, labels, f"{question} {match.note or ''}") if found else []
    return Answer(question, text, sources, cited, items,
                  grounded=not found or (bool(cited) and not invalid and not unsupported),
                  invalid_citations=invalid, found=found, price_note=match.note, unsupported=unsupported)
