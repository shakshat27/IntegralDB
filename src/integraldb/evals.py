"""A small, honest eval: questions over the synthetic demo documents with the expected facts and the
documents they must be cited from. Run it with the fake provider to test retrieval and citations
offline, and with OpenAI to measure the real extraction + answer quality."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

from .providers import Provider
from .qa import ask
from .store import Store


@dataclass
class CaseResult:
    id: str
    question: str
    retrieved: bool     # an expected document is among the evidence given to the model
    answered: bool      # every expected fact is in the answer (or "not found" when that is expected)
    cited: bool         # the answer cites an expected document, and no citation is invented
    answer: str

    @property
    def passed(self) -> bool:
        return self.retrieved and self.answered and self.cited


def load_cases(name: str = "demo") -> list[dict]:
    return json.loads(resources.files("integraldb").joinpath(f"evals/{name}.json").read_text(encoding="utf-8"))


def run_eval(store: Store, provider: Provider, cases: list[dict] | None = None) -> list[CaseResult]:
    out = []
    for c in cases or load_cases():
        a = ask(store, provider, c["question"])
        if c.get("expect_not_found"):
            ok = not a.found or not a.sources
            out.append(CaseResult(c["id"], c["question"], True, ok, not a.invalid_citations, a.text))
            continue
        files = set(c["sources"])
        retrieved = any(s.file in files for s in a.sources)
        answered = all(e.lower() in a.text.lower() for e in c["expect"])
        cited = any(s.file in files for s in a.cited) and not a.invalid_citations
        out.append(CaseResult(c["id"], c["question"], retrieved, answered, cited, a.text))
    return out


def summary(results: list[CaseResult]) -> str:
    n = len(results)
    pct = lambda k: sum(getattr(r, k) for r in results)  # noqa: E731
    return (f"{sum(r.passed for r in results)}/{n} passed | retrieval {pct('retrieved')}/{n} | "
            f"answer {pct('answered')}/{n} | citations {pct('cited')}/{n}")
