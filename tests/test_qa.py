import re
import subprocess
from types import SimpleNamespace

import numpy as np

from integraldb.config import Settings
from integraldb.evals import run_eval
from integraldb.providers import Extraction, FakeProvider, OpenAIProvider
from integraldb.qa import ask, find_items, search_chunks


def test_cheapest_compares_suppliers_on_the_exact_item(indexed):
    rows = find_items(indexed, "Who sells the M8 x 30 hex bolt cheapest?")
    # not M6/M10 bolts; INR quotes ranked among themselves, the EUR quote is not "cheapest" at 0.14
    assert [r["sku"] for r in rows] == ["BB-830-Z", "AF-HB-0830", "RS-8x30-8.8"]


def test_mixed_currencies_are_not_ranked_against_each_other(indexed, provider):
    a = ask(indexed, provider, "Who sells the M8 x 30 hex bolt cheapest?")
    assert a.price_note and "EUR per piece" in a.price_note and "INR per piece" in a.price_note
    assert a.text.startswith("These prices are in different currencies")
    one = ask(indexed, provider, "Which is the cheapest M10 x 40 hex bolt?")
    assert one.price_note is None and one.items[0]["sku"] == "AF-HB-1040"


def test_supplier_mention_filters_rows(indexed):
    rows = find_items(indexed, "price of the M8 x 30 hex bolt from Acme")
    assert [r["sku"] for r in rows] == ["AF-HB-0830"]
    # "bolt" is a product word, so it doesn't select the supplier "Bolt Brothers" on its own
    rows = find_items(indexed, "hex bolt M10 x 40 price")
    assert {r["sku"] for r in rows} == {"AF-HB-1040", "BB-1040-Z"}
    rows = find_items(indexed, "M8 x 30 hex bolt from Rhein")
    assert [r["sku"] for r in rows] == ["RS-8x30-8.8"]


def test_exact_part_number_found_by_keyword_search(indexed, provider):
    hits = search_chunks(indexed, provider, "KX-230")
    assert hits and hits[0]["file"] == "acme_bearings_addendum.pdf"


def test_nothing_relevant_means_no_llm_call(indexed, provider):
    a = ask(indexed, provider, "What is the price of a titanium flux capacitor?")
    assert not a.found and a.sources == [] and provider.calls["answer"] == 0


def test_invented_citations_are_flagged(indexed):
    class Liar(FakeProvider):
        def answer(self, question, context):
            return "It costs 9.99 INR [S42]."
    a = ask(indexed, Liar(), "price of AF-WS-08 washer")
    assert not a.grounded and a.invalid_citations == ["S42"]


def test_uncited_answer_is_not_grounded(indexed):
    class Vague(FakeProvider):
        def answer(self, question, context):
            return "Probably around 10 rupees."
    assert not ask(indexed, Vague(), "price of AF-WS-08 washer").grounded


def test_offline_eval_passes(indexed, provider):
    results = run_eval(indexed, provider)
    failed = [(r.id, r.answer) for r in results if not r.passed]
    assert not failed


def test_openai_provider_uses_structured_outputs_and_batches_embeddings():
    calls = []

    class Responses:
        def parse(self, **kw):
            calls.append(("parse", kw))
            return SimpleNamespace(output_parsed=Extraction(supplier_name="X", document_type="other",
                                                            products=[], line_items=[]))

        def create(self, **kw):
            calls.append(("create", kw))
            return SimpleNamespace(output_text="ok [S1]")

    class Embeddings:
        def create(self, model, input):
            calls.append(("embed", len(input)))
            return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1.0, float(i)]) for i in range(len(input))])

    client = SimpleNamespace(responses=Responses(), embeddings=Embeddings())
    p = OpenAIProvider(Settings(_env_file=None, OPENAI_API_KEY="unused"), client=client)
    assert p.extract([(1, "text")], "pricing").supplier_name == "X"
    kind, kw = calls[0]
    assert kind == "parse" and kw["text_format"] is Extraction and "=== PAGE 1 ===" in kw["input"]
    vecs = p.embed([f"t{i}" for i in range(200)])
    assert [c[1] for c in calls if c[0] == "embed"] == [96, 96, 8]
    assert vecs.shape == (200, 2) and np.allclose(np.linalg.norm(vecs, axis=1), 1)


def test_openai_provider_reports_missing_structured_output():
    client = SimpleNamespace(responses=SimpleNamespace(
        parse=lambda **kw: SimpleNamespace(output_parsed=None, incomplete_details="max_output_tokens")))
    p = OpenAIProvider(Settings(_env_file=None, OPENAI_API_KEY="unused"), client=client)
    try:
        p.extract([(1, "x")], "")
    except Exception as exc:
        assert "max_output_tokens" in str(exc)
    else:
        raise AssertionError("expected an error")


def test_no_secrets_in_tracked_files():
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    pattern = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9_\-]{20,}|eyJhbGciOi[0-9A-Za-z_\-.]{40,}|BEGIN PRIVATE KEY")
    hits = []
    for f in files:
        if f.endswith("test_qa.py"):   # this file holds the patterns themselves
            continue
        try:
            text = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if pattern.search(text):
            hits.append(f)
    assert hits == []
