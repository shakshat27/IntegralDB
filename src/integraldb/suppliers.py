"""Supplier name normalisation, so "Acme Fasteners Pvt. Ltd." and "ACME FASTENERS PRIVATE LIMITED" are one supplier."""

from __future__ import annotations

import re
import unicodedata

LEGAL_WORDS = {
    "ltd", "limited", "pvt", "private", "inc", "incorporated", "llc", "llp", "gmbh", "co", "company",
    "corp", "corporation", "plc", "sa", "ag", "bv", "srl", "spa", "kg", "pte", "the", "and",
}


def supplier_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    words = re.findall(r"[a-z0-9]+", s)
    core = [w for w in words if w not in LEGAL_WORDS]
    return " ".join(core or words)
