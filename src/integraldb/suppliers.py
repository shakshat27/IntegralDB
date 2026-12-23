"""Supplier name normalisation, so "Acme Fasteners Pvt. Ltd." and "ACME FASTENERS PRIVATE LIMITED" are one supplier."""

from __future__ import annotations

import re

from .text import fold

LEGAL_WORDS = {
    "ltd", "limited", "pvt", "private", "inc", "incorporated", "llc", "llp", "gmbh", "co", "company",
    "corp", "corporation", "plc", "sa", "ag", "bv", "srl", "spa", "kg", "pte", "the", "and",
}


def supplier_key(name: str) -> str:
    s = fold(name).replace("&", " and ")
    s = re.sub(r"\b(?:[^\W\d_]\.){2,}(?:[^\W\d_]\b)?", lambda m: m.group(0).replace(".", ""), s)     # S.r.l. -> srl
    words = re.findall(r"[^\W_]+", s)       # any script: dropping non-Latin letters would merge unrelated suppliers
    core = [w for w in words if w not in LEGAL_WORDS]
    return " ".join(core or words)
