import re
import subprocess
from pathlib import Path

import pytest

from integraldb.evals import run_eval
from integraldb.providers import FakeProvider
from integraldb.qa import ask, find_items, match_items, search_chunks
from integraldb.store import DocContent, EmbeddingMismatch

ROOT = Path(__file__).parents[1]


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


def add_rows(store, rows, name="extra.pdf", supplier="Extra Supplies Ltd"):
    doc = store.upsert_document("test", name, name=name)
    items = [dict(sku=sku, description=desc, price=price, currency=cur, unit=unit, min_qty=None, page=1)
             for sku, desc, price, cur, unit in rows]
    store.replace_content(doc, DocContent(supplier, line_items=items), "fake:hashed-bow-512", status="ok")


@pytest.mark.parametrize("question", ["cheapest M8x30 hex bolt", "cheapest M8X30mm hex bolts", "lowest price hex bolt M8 × 30"])
def test_sizes_match_however_they_are_written(indexed, question):
    # these used to return the M6 bolt as the "cheapest M8x30"
    assert [r["sku"] for r in find_items(indexed, question)] == ["BB-830-Z", "AF-HB-0830", "RS-8x30-8.8"]


@pytest.mark.parametrize("code", ["KX220", "KX 220", "kx-220"])
def test_part_numbers_match_however_they_are_written(indexed, provider, code):
    assert [r["sku"] for r in find_items(indexed, f"price of {code}")] == ["KX-220"]
    assert search_chunks(indexed, provider, code)[0]["file"] == "acme_bearings_addendum.pdf"


def test_another_size_is_not_offered_as_a_match(indexed):
    m = match_items(indexed, "cheapest M12 x 80 hex bolt")
    assert m.rows == [] and "m12" in m.note and "80" in m.note
    # both sizes exist, but not on one row
    assert match_items(indexed, "M6 x 40 hex bolt price").rows == []


@pytest.mark.parametrize("asked, printed", [("24V", "24 V DC"), ("24 V", "24V DC"), ("0.75kW", "0.75 kW"), ("0.75 kW", "0.75kW")])
def test_values_match_with_or_without_a_space_before_the_unit(store, asked, printed):
    add_rows(store, [("R-1", f"Relay {printed}", 5, "EUR", "piece"), ("R-2", "Relay 12 V", 4, "EUR", "piece")])
    m = match_items(store, f"price of {asked} relay")
    assert [r["sku"] for r in m.rows] == ["R-1"] and m.note is None


def test_a_spec_question_gets_no_remark_about_price_rows(indexed):
    m = match_items(indexed, "Which bolt size does the SD200 servo drive need?")
    assert m.rows == [] and m.note is None


def test_a_source_label_or_page_is_not_evidence_for_a_number(indexed):
    a = ask(indexed, says("It costs 1 INR [S1]."), "price of KX-220")
    assert a.unsupported == ["1"]
    assert ask(indexed, says("245.00 INR, see page 1 [S1]."), "price of KX-220").grounded
    assert ask(indexed, says("245.00 INR, see page 7 [S1]."), "price of KX-220").unsupported == ["7"]


def test_a_quantity_in_the_question_is_not_a_size(indexed):
    m = match_items(indexed, "price of 500 pieces of M8 x 30 hex bolt")
    assert len(m.rows) == 3 and "mentions" not in m.note


def test_plurals_and_supplier_only_questions(indexed):
    assert [r["sku"] for r in find_items(indexed, "cheapest washers")] == ["AF-WS-08"]
    m = match_items(indexed, "What does Acme sell?")
    assert m.total == 43 and len(m.rows) == 12 and "Showing 12 of 43" in m.note


def test_cheapest_considers_every_row_and_every_currency(store):
    rows = [(f"W-{i}", "Spring washer zinc", 100 + i, "INR", "piece") for i in range(400)]
    add_rows(store, rows + [("W-LOW", "Spring washer zinc, long description that ranks this row last by keyword", 1, "INR", "piece"),
                            ("W-EUR", "Spring washer zinc", 0.5, "EUR", "piece")])
    m = match_items(store, "cheapest spring washer")
    assert m.rows[0]["sku"] == "W-LOW"
    assert "W-EUR" in [r["sku"] for r in m.rows] and "different currencies" in m.note


def test_currency_and_unit_spellings_are_comparable(store):
    add_rows(store, [("A", "Dowel pin", 3, "Rs.", "pcs"), ("B", "Dowel pin", 2, "INR", "piece"), ("C", "Dowel pin", None, "INR", "each")])
    m = match_items(store, "cheapest dowel pin")
    assert [r["sku"] for r in m.rows] == ["B", "A", "C"] and m.note is None


def says(text):
    class Says(FakeProvider):
        def answer(self, question, context):
            return text
    return Says()


def test_numbers_must_come_from_the_cited_source(indexed):
    q = "What is the price of KX-220?"
    assert ask(indexed, says("KX-220 costs 245.00 INR, minimum 50 [S1]."), q).grounded
    a = ask(indexed, says("KX-220 costs 254.00 INR [S1]."), q)
    assert not a.grounded and a.unsupported == ["254.00"] and "254.00" in a.warning


def test_not_found_does_not_excuse_an_uncited_claim(indexed):
    a = ask(indexed, says("It costs 9 INR. The warranty is not found in the indexed documents."), "price of KX-220")
    assert not a.grounded
    a = ask(indexed, says("Not found in the indexed documents."), "price of KX-220")
    assert a.grounded and not a.found and a.warning is None


@pytest.mark.parametrize("cite", ["[S1, S2]", "[S1][S2]", "[s1 and S2]", "[1; 2]"])
def test_citation_styles(indexed, cite):
    a = ask(indexed, says(f"Bolt Brothers sells it {cite}."), "Who sells the M8 x 30 hex bolt cheapest?")
    assert a.grounded and [s.label for s in a.cited] == ["S1", "S2"]
    assert ask(indexed, says("Yes [S1, S99]."), "price of KX-220").invalid_citations == ["S99"]


def test_ask_refuses_an_index_from_another_embedding_model(indexed):
    class SameSize(FakeProvider):
        embedding_id = "ollama:other:latest/p1"
    with pytest.raises(EmbeddingMismatch, match="reindex"):
        ask(indexed, SameSize(), "Does the SD200 need a braking resistor?")

    class SameName(FakeProvider):
        DIM = 256
    with pytest.raises(EmbeddingMismatch, match="256 dimensions"):
        ask(indexed, SameName(), "Does the SD200 need a braking resistor?")


def test_sources_are_trimmed_to_the_models_context(indexed):
    seen = {}

    class Small(FakeProvider):
        def context_budget(self, question):
            return 300

        def answer(self, question, context):
            seen["context"] = context
            return super().answer(question, context)
    a = ask(indexed, Small(), "Who sells the M8 x 30 hex bolt cheapest?")
    assert 0 < len(a.sources) < len(ask(indexed, FakeProvider(), a.question).sources)
    assert f"[S{len(a.sources)}]" in seen["context"] and f"[S{len(a.sources) + 1}]" not in seen["context"]


def test_text_sources_name_their_supplier(indexed, provider):
    a = ask(indexed, provider, "Which gripper has a gripping force of 400 N?")
    assert a.sources[0].supplier == "Nordic Motion GmbH"


def test_no_secrets_in_tracked_files():
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    pattern = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9_\-]{20,}|eyJhbGciOi[0-9A-Za-z_\-.]{40,}|BEGIN PRIVATE KEY")
    hits = []
    for f in files:
        if f.endswith("test_qa.py"):   # this file holds the patterns themselves
            continue
        try:
            text = open(ROOT / f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if pattern.search(text):
            hits.append(f)
    assert hits == []
