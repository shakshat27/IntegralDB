"""Text helpers shared by ingestion and search: tokens, part-number matching, printed numbers, token estimates."""

from __future__ import annotations

import re
import unicodedata

_COMBINING = re.compile(r"[\u0300-\u036f]")
_TOKEN = re.compile(r"[^\W_]+(?:[.\-_/][^\W_]+)*")
_DIMS = re.compile(r"(?<![^\W_])([^\W\d_]{0,2}\d+(?:\.\d+)?)((?:\s*x\s*\d+(?:\.\d+)?)+)")

UNITS = ("mm", "cm", "m", "kg", "g", "v", "vac", "vdc", "a", "ma", "w", "kw", "n", "nm", "bar", "hz")
_UNIT = re.compile(rf"(?<![^\W_])(?<![.\-/])(\d+(?:\.\d+)?)({'|'.join(UNITS)})(?![^\W_])")


def fold(text: str) -> str:
    """Lower case, without accents, with one spelling for multiplication signs and dashes."""
    s = _COMBINING.sub("", unicodedata.normalize("NFKD", text.replace("ß", "ss")))
    return s.lower().replace("×", "x").translate({0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2212: "-"})


def tokens(text: str) -> list[str]:
    """Words and codes. Sizes and values with units come out the same however they are printed:
    M8x30mm = M8 x 30 mm, 24V = 24 V."""
    s = _DIMS.sub(lambda m: re.sub(r"\s*x\s*", " x ", m.group(0)) + " ", fold(text))
    return _TOKEN.findall(_UNIT.sub(r"\1 \2", s))


def _with_units(words: list[str]) -> list[str]:
    """"24 v" -> "24v": the full-text index keeps that as one word, and so does a name like "3M"."""
    return [a + b for a, b in zip(words, words[1:]) if b in UNITS and a.replace(".", "").isdigit()]


def compact(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word) if word.isascii() else word


def singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.isalpha() and word.endswith("s") and not word.endswith("ss") else word


def _joined_codes(words: list[str]) -> dict[int, str]:
    """"KX 220" -> {0: "kx220"}: a short letter group followed by a number is probably one code."""
    return {i: a + compact(b) for i, (a, b) in enumerate(zip(words, words[1:]))
            if a.isalpha() and 2 <= len(a) <= 5 and b[0].isdigit() and len(compact(b)) >= 2}


def match_keys(text: str) -> set[str]:
    """Every form under which a question word may match this text."""
    words = tokens(text)
    keys = set(words) | {singular(w) for w in words} | set(_joined_codes(words).values()) | set(_with_units(words))
    for w in words:
        if any(ch.isdigit() for ch in w):
            keys.add(compact(w))
        keys.update(p for p in re.split(r"[\-_/]", w) if p)
    return keys


def covered(words: list[str], keys: set[str]) -> set[str]:
    """The question words found in ``keys`` (from match_keys)."""
    hit = {w for w in words if w in keys or singular(w) in keys
           or (any(ch.isdigit() for ch in w) and compact(w) in keys)}
    for i, joined in _joined_codes(words).items():
        if joined in keys:
            hit.update(words[i:i + 2])
    return hit


def fts_query(text: str, stop: set[str]) -> str | None:
    """An FTS5 OR query with the spelling variants of codes and dimensions ("kx220" / "kx-220" / "kx 220")."""
    words = tokens(text)
    terms: dict[str, None] = {}
    for w in words:
        if w in stop or (len(w) == 1 and w.isalpha()):
            continue
        for v in (w, singular(w)):
            terms[f'"{v}"'] = None
        if w.isalpha():
            terms[f'"{singular(w)}s"'] = None
        elif m := re.fullmatch(r"([a-z]{2,5})[\-_/]?(\d.*)", w):
            for sep in ("", "-", " "):
                terms[f'"{m[1]}{sep}{m[2]}"'] = None
    for i in _joined_codes(words):
        terms[f'"{words[i]}{words[i + 1]}"'] = terms[f'"{words[i]}-{words[i + 1]}"'] = None
    terms.update((f'"{w}"', None) for w in _with_units(words))
    for m in _DIMS.finditer(fold(text)):
        joined = re.sub(r"\s+", "", m.group(0))
        terms[f'"{joined}"*'] = None
    return " OR ".join(terms) or None


# ---------------- numbers as printed ----------------

_NUMBER = re.compile(r"\d+(?:[.,'’]\d+)*")
_SPACED = re.compile(r"(?<!\d)\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?(?!\d)")


def _readings(tok: str) -> set[float]:
    tok = re.sub(r"[ \u00a0\u202f'’]", "", tok)
    seps = re.findall(r"[.,]", tok)
    if not seps:
        return {float(tok)}
    last = seps[-1]
    head, _, tail = tok.rpartition(last)
    as_int = float(re.sub(r"[.,]", "", tok))
    as_dec = float(re.sub(r"[.,]", "", head) + "." + tail)
    if last in seps[:-1]:                       # 1,25,000 or 1.234.567: a repeated mark groups thousands
        return {as_int}
    if len(seps) == 1 and len(tail) == 3:       # 1,234 or 1.234: could be either
        return {as_int, as_dec}
    return {as_dec}


def number_values(text: str) -> set[float]:
    """Every value the printed numbers in ``text`` could stand for (1,234.50 and 1.234,50 are both 1234.5)."""
    out: set[float] = set()
    for rx in (_NUMBER, _SPACED):
        for tok in rx.findall(text):
            out |= _readings(tok)
    return out


# ---------------- token budget ----------------

_PIECE = re.compile(r"[a-z]+|[A-Z]+|\s*\n\s*|[^\sa-zA-Z]")


def estimate_tokens(text: str) -> int:
    """A deliberately high estimate, for budgeting prompts without the model's tokenizer. Digits and
    punctuation count one each: in a price list they dominate, and "4 characters per token" is far too low."""
    n = 0
    for p in _PIECE.findall(text):
        if p[0].isascii() and p[0].isalpha():
            n += -(-len(p) // (4 if p[0].islower() else 2))
        else:
            n += 1 if p.isascii() else 2
    return n


# ---------------- display ----------------


def plain(text: str) -> str:
    """For Markdown (the web app): document and model text shown as written: "$12 ... $15" is not a formula, and a document must not be
    able to make the page load an image or show a link."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-!|$~:])", r"\\\1", text).replace("\n", "  \n")
