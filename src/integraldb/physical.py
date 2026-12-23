"""Physical values from datasheet text: read, converted to SI, checked, and tied to the printed line.

No model is involved. A value counts only if a known quantity name, a number and a unit of the right
dimension are printed together on the page. Anything unclear is reported, never guessed.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

_PI = math.pi
_LBF = 4.4482216152605
_IN = 0.0254
# unit (normalised spelling) -> (dimension, factor to SI)
UNITS: dict[str, tuple[str, float]] = {
    "kg": ("mass", 1), "g": ("mass", 1e-3), "lb": ("mass", 0.45359237), "lbs": ("mass", 0.45359237),
    "nm": ("torque", 1), "n.m": ("torque", 1), "mnm": ("torque", 1e-3), "knm": ("torque", 1e3), "ncm": ("torque", 1e-2),
    "kgfm": ("torque", 9.80665), "kgf.m": ("torque", 9.80665), "kgfcm": ("torque", 0.0980665), "kgf.cm": ("torque", 0.0980665),
    "ozin": ("torque", _LBF / 16 * _IN), "oz-in": ("torque", _LBF / 16 * _IN),
    "lbin": ("torque", _LBF * _IN), "lb-in": ("torque", _LBF * _IN), "in-lb": ("torque", _LBF * _IN),
    "lbft": ("torque", _LBF * 0.3048), "lb-ft": ("torque", _LBF * 0.3048), "ft-lb": ("torque", _LBF * 0.3048),
    "kgm2": ("inertia", 1), "kg.m2": ("inertia", 1), "kgcm2": ("inertia", 1e-4), "kg.cm2": ("inertia", 1e-4),
    "kgmm2": ("inertia", 1e-6), "kg.mm2": ("inertia", 1e-6), "gcm2": ("inertia", 1e-7), "g.cm2": ("inertia", 1e-7),
    "rpm": ("speed", 2 * _PI / 60), "r/min": ("speed", 2 * _PI / 60), "min-1": ("speed", 2 * _PI / 60), "rad/s": ("speed", 1),
    "arcmin": ("angle", _PI / 10800), "arc-min": ("angle", _PI / 10800), "arcsec": ("angle", _PI / 648000),
    "arc-sec": ("angle", _PI / 648000), "deg": ("angle", _PI / 180), "°": ("angle", _PI / 180), "rad": ("angle", 1),
    "nm/rad": ("stiffness", 1), "nm/arcmin": ("stiffness", 10800 / _PI), "knm/rad": ("stiffness", 1e3),
    "n": ("force", 1), "kn": ("force", 1e3), "lbf": ("force", _LBF),
    "mm": ("length", 1e-3), "cm": ("length", 1e-2), "m": ("length", 1), "in": ("length", _IN),
    "w": ("power", 1), "kw": ("power", 1e3),
}
SI = {"mass": "kg", "torque": "N·m", "inertia": "kg·m²", "speed": "rad/s", "angle": "rad", "stiffness": "N·m/rad",
      "force": "N", "length": "m", "power": "W", "ratio": ""}


@dataclass(frozen=True)
class Quantity:
    key: str
    dimension: str
    names: str  # regular expression
    low: float  # plausible range in SI, for one industrial component
    high: float


QUANTITIES = (
    Quantity("gear_ratio", "ratio", r"(?:gear|reduction|transmission)\s+ratio", 1, 1e5),
    Quantity("backlash", "angle", r"(?:max(?:imum|\.)?\s+)?backlash", 1e-6, 0.2),
    Quantity("torsional_stiffness", "stiffness", r"torsional\s+(?:stiffness|rigidity)", 1, 1e9),
    Quantity("inertia", "inertia", r"(?:mass\s+)?(?:moment\s+of\s+inertia|rotor\s+inertia|inertia)", 1e-10, 1e3),
    Quantity("friction_torque", "torque", r"(?:friction(?:al)?|breakaway|starting|no-?load(?:\s+running)?)\s+torque", 1e-6, 1e4),
    Quantity("peak_torque", "torque", r"(?:peak|max(?:imum|\.)?|acceleration|stall)\s+(?:output\s+)?torque", 1e-4, 1e6),
    Quantity("rated_torque", "torque", r"(?:rated|nominal|continuous)\s+(?:output\s+)?torque", 1e-4, 1e6),
    Quantity("max_speed", "speed", r"(?:max(?:imum|\.)?|peak)\s+(?:input\s+|output\s+)?speed", 1e-3, 2e4),
    Quantity("rated_speed", "speed", r"(?:rated|nominal)\s+(?:input\s+|output\s+)?speed", 1e-3, 2e4),
    Quantity("rated_power", "power", r"(?:rated|nominal)\s+(?:output\s+)?power", 1e-2, 1e7),
    Quantity("axial_load", "force", r"(?:max(?:imum|\.)?\s+|permissible\s+)?axial\s+(?:load|force)", 1e-2, 1e8),
    Quantity("radial_load", "force", r"(?:max(?:imum|\.)?\s+|permissible\s+)?radial\s+(?:load|force)", 1e-2, 1e8),
    Quantity("diameter", "length", r"(?:outer|outside|body|housing)\s+diameter", 1e-4, 10),
    Quantity("length", "length", r"(?:overall|body|housing|total)\s+length", 1e-4, 20),
    Quantity("mass", "mass", r"(?:net\s+)?(?:mass|weight)", 1e-5, 1e5),
)
_NAME = [(q, re.compile(rf"^\W*(?:{q.names})\b", re.I)) for q in QUANTITIES]
# One token per printed number, commas included, so "1,25" can never be split into 1 and 25.
_NUM = r"[-+]?(?:\d[\d.,]*\d|\d|\.\d+)(?:[eE][-+]?\d+)?"
_SCALE = re.compile(r"[x×*·]\s*10\s*\^?\s*([-+]?\d+)", re.I)
_UNIT_PAT = "|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True))


def _norm(text: str) -> str:
    t = text.translate(str.maketrans("−–⁻⁰¹²³⁴⁵⁶⁷⁸⁹″", "---0123456789\"")).replace("\u00a0", " ")
    return re.sub(r"\s*[·•⋅]\s*(?=[a-zA-Z])", ".", t)


def _unit(text: str) -> tuple[str, str] | None:
    """(known unit, spelling as printed) in a piece of text such as "[kg·cm²]" or "x10^-4 kgm^2"."""
    t = _SCALE.sub(" ", text).replace("^", "")
    t = re.sub(r"(?<=[a-z])\s+(?=m\b|cm\b|m2\b|cm2\b|mm2\b)", "", t, flags=re.I)
    for m in re.finditer(rf"(?<![A-Za-z])({_UNIT_PAT})(?![A-Za-z0-9/])", t, re.I):
        if m[1] in ("NM", "nm"):  # nanometres or shouting: not clear enough
            return None
        return m[1].lower(), m[1]
    return None


@dataclass(frozen=True)
class Fact:
    part: str | None
    key: str
    value: float  # SI
    unit: str  # SI unit
    printed: str  # number and unit as printed
    page: int
    line: str  # the printed line, for checking by eye


@dataclass(frozen=True)
class Problem:
    page: int
    line: str
    reason: str


def _number(s: str) -> float | None:
    """Plain numbers and 1,250 or 1,250.5. Anything else, such as a decimal comma, is refused as unclear."""
    if "," in s and not re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"\s*\|\s*|\t+|\s{2,}", line.strip()) if c.strip()]


def extract(pages: list[str]) -> tuple[list[Fact], list[Problem]]:
    """Facts and problems from page texts (page numbers start at 1).

    Understands "Name: 1.2 kg" lines, and tables with one part per column under a header row that
    starts with Model, Size, Type or Part.
    """
    facts: list[Fact] = []
    problems: list[Problem] = []
    for page, text in enumerate(pages, 1):
        header: list[str] = []
        part: str | None = None
        for raw in text.splitlines():
            line = _norm(raw).strip()
            if not line:
                continue
            cells = _cells(line)
            if re.match(r"(model|size|type|product|part(?:\s*(?:no|number))?)\b", cells[0], re.I) and not re.match(r"type\s+of", line, re.I):
                rest = cells[1:]
                if len(rest) > 1:
                    header, part = rest, None
                    continue
                one = rest[0] if rest else re.sub(r"^[^:]*:?\s*", "", line) if ":" in line else ""
                if one:
                    header, part = [], one
                continue
            q = next((q for q, rx in _NAME if rx.search(line)), None)
            if q is None:
                continue
            m = next(rx for qq, rx in _NAME if qq is q).search(line)
            body = line[m.end():]
            values, reason = _values(q, body, len(header) or 1)
            if reason:
                problems.append(Problem(page, raw.strip(), reason))
                continue
            for i, (v, printed) in enumerate(values):
                if not q.low <= v <= q.high:
                    problems.append(Problem(page, raw.strip(), f"{q.key} of {v:g} {SI[q.dimension]} is outside the plausible range"))
                    continue
                facts.append(Fact(header[i] if header else part, q.key, v, SI[q.dimension], printed, page, raw.strip()))
    return facts, problems


def _values(q: Quantity, body: str, want: int) -> tuple[list[tuple[float, str]], str | None]:
    if q.dimension == "ratio":
        found = [(a, b) for a, b in re.findall(rf"({_NUM})(?:\s*:\s*({_NUM}))?", body)]
        out = []
        for a, b in found:
            x, y = _number(a), _number(b) if b else 1.0
            if x is None or not y:
                return [], "number format is unclear"
            if b and x == 1:  # "1:100" is a reduction of 100
                x, y = y, 1.0
            out.append((x / y, f"{a}:{b}" if b else a))
        return (out, None) if len(out) == want else ([], f"{len(out)} values for {want} column(s)")
    found_unit = _unit(body)
    if found_unit is None:
        return [], "no unit printed, or not one I know"
    unit, spelling = found_unit
    dim, factor = UNITS[unit]
    if dim != q.dimension:
        return [], f"the unit {unit} does not fit {q.key}"
    scales = _SCALE.findall(body)
    if len(set(scales)) > 1:
        return [], "several powers of ten on one line"
    scale = 10.0 ** int(scales[0]) if scales else 1.0
    rest = _SCALE.sub(" ", body)
    rest = re.sub(r"[\[(][^\])]*[\])]", " ", rest)  # a unit or note in brackets
    rest = re.sub(rf"(?<![A-Za-z])(?:{_UNIT_PAT})(?![A-Za-z])", " ", rest.replace("^", ""), flags=re.I)
    if re.search(r"\d\s*(?:\.\.\.|to|~|/)\s*\d|\d\s*-\s*\d", rest):
        return [], "a range, not one value"
    tokens = re.findall(_NUM, rest)
    nums = [_number(t) for t in tokens]
    if None in nums:
        return [], "number format is unclear"
    if len(nums) != want:
        return [], f"{len(nums)} values for {want} column(s)"
    e = f"×10^{scales[0]} " if scales else ""
    return [(n * scale * factor, f"{t} {e}{spelling}") for n, t in zip(nums, tokens)], None


def assemble(facts: list[Fact], part: str) -> tuple[dict[str, Fact], list[str]]:
    """One value per quantity for a part. Two different printed values are a conflict and drop out."""
    got: dict[str, Fact] = {}
    notes: list[str] = []
    conflict: set[str] = set()
    for f in facts:
        if (f.part or "").casefold() != part.casefold():
            continue
        old = got.get(f.key)
        if old and not math.isclose(old.value, f.value, rel_tol=0.01):
            conflict.add(f.key)
            notes.append(f"{f.key}: {old.printed} (p.{old.page}) and {f.printed} (p.{f.page}) disagree; left out")
        got.setdefault(f.key, f)
    for k in conflict:
        got.pop(k)
    notes += _physics(got)
    return got, notes


def _physics(g: dict[str, Fact]) -> list[str]:
    """Checks that combine values: a wrong unit usually breaks one of them."""
    out = []
    v = {k: f.value for k, f in g.items()}
    if "rated_torque" in v and "peak_torque" in v and v["rated_torque"] > v["peak_torque"] * 1.001:
        out.append("rated torque is higher than peak torque: check both")
    if {"rated_power", "rated_torque", "rated_speed"} <= v.keys():
        p = v["rated_torque"] * v["rated_speed"]
        if not 0.5 <= p / v["rated_power"] <= 2:
            out.append(f"rated torque x rated speed gives {p:.4g} W, but {v['rated_power']:.4g} W is printed: check the units")
    if {"mass", "inertia", "diameter"} <= v.keys() and v["inertia"] > v["mass"] * (v["diameter"] / 2) ** 2:
        out.append("inertia is larger than this mass could have inside this diameter: check the units")
    return out


def to_dict(got: dict[str, Fact]) -> dict:
    return {k: asdict(f) for k, f in got.items()}
