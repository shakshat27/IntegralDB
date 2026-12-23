import time

import pytest

from integraldb.demo import ACME, ACME_ALT, _price_list
from integraldb.ingest import EmptySource, check_items, merge_extractions, sync
from integraldb.pdf import chunk_pages, pages_without_text, read_pages
from integraldb.providers import Extraction, FakeProvider, LineItem, OutputError, Product, ProviderError, ProviderUnavailable, Spec
from integraldb.sources import FolderSource
from integraldb.store import EmbeddingMismatch, Store
from integraldb.suppliers import supplier_key


def test_supplier_names_are_normalised():
    assert supplier_key(ACME) == supplier_key(ACME_ALT) == "acme fasteners"
    assert supplier_key("Smith & Sons Co.") == supplier_key("SMITH AND SONS COMPANY")
    assert supplier_key("Nordic Motion GmbH") != supplier_key("Nordic Drives GmbH")


def test_chunks_stay_on_their_page_and_overlap():
    pages = ["a" * 50 + "\n" + "b" * 2000, "", "c" * 100]
    chunks = chunk_pages(pages, size=600, overlap=100)
    assert {p for p, _ in chunks} == {1, 3}
    assert all(len(t) <= 600 for _, t in chunks)
    assert len([1 for p, _ in chunks if p == 1]) >= 4


def test_folder_sync_indexes_everything(indexed):
    st = indexed.stats()
    assert st["documents"] == {"ok": 6, "needs_ocr": 1}
    assert st["suppliers"] == 4                     # the two Acme spellings are one supplier
    assert "Acme Fasteners Pvt. Ltd." in [s["name"] for s in indexed.suppliers()]   # nicer spelling kept
    assert st["line_items"] == 47                   # all rows of the 3-page price list, not one "product"
    pages = {r[0] for r in indexed.db.execute(
        "SELECT i.page FROM line_items i JOIN documents d ON d.id=i.document_id WHERE d.name LIKE 'acme_fasteners%'")}
    assert pages == {1, 2, 3}


def test_scanned_pdf_is_flagged_not_silently_empty(indexed):
    doc = [d for d in indexed.documents() if d["name"] == "old_relay_scan.pdf"][0]
    assert doc["status"] == "needs_ocr" and doc["pages"] == 1


def test_resync_unchanged_costs_nothing(indexed, provider, docs, settings):
    before = dict(provider.calls)
    rep = sync(indexed, provider, FolderSource(docs), settings)
    assert len(rep.unchanged) == 7 and not (rep.added or rep.updated or rep.failed)
    assert dict(provider.calls) == before


def test_changed_file_is_reprocessed_and_old_rows_replaced(indexed, provider, docs, settings):
    time.sleep(0.01)
    _price_list(docs / "pricing" / "bolt_brothers_quote_q4.pdf", "Bolt Brothers Ltd", "Quotation Q1 2027", [
        ("BB-830-Z", "Hex bolt M8 x 30 mm, zinc plated, grade 8.8", 10.75, "INR", "piece", 250)])
    rep = sync(indexed, provider, FolderSource(docs), settings)
    assert rep.updated == ["bolt_brothers_quote_q4.pdf"]
    prices = [r[0] for r in indexed.db.execute("SELECT price FROM line_items WHERE sku='BB-830-Z'")]
    assert prices == [10.75]
    assert indexed.db.execute("SELECT count(*) FROM line_items WHERE sku='BB-NN-8'").fetchone()[0] == 0


def test_deleted_file_is_removed_with_its_rows(indexed, provider, docs, settings):
    (docs / "pricing" / "bolt_brothers_quote_q4.pdf").unlink()
    rep = sync(indexed, provider, FolderSource(docs), settings)
    assert rep.removed == ["bolt_brothers_quote_q4.pdf"]
    assert indexed.db.execute("SELECT count(*) FROM line_items WHERE sku LIKE 'BB-%'").fetchone()[0] == 0
    assert "Bolt Brothers Ltd" not in [s["name"] for s in indexed.suppliers()]
    assert indexed.db.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'brothers'").fetchone()[0] == 0


def test_failure_records_real_cause_and_retries_are_bounded(store, docs, settings):
    prov = FakeProvider(fail_on="Nordic Motion")
    rep = sync(store, prov, FolderSource(docs), settings)
    assert set(rep.failed) == {"nordic_gx40_gripper.pdf", "nordic_sd200_servo_drive.pdf"}
    doc = store.get_document(FolderSource(docs).name, "specs/nordic_sd200_servo_drive.pdf")
    assert doc["status"] == "error" and "ExtractionError: simulated provider failure" in doc["error"]
    for _ in range(settings.max_attempts - 1):
        sync(store, prov, FolderSource(docs), settings)
    rep = sync(store, prov, FolderSource(docs), settings)
    assert set(rep.skipped_failed) == {"nordic_gx40_gripper.pdf", "nordic_sd200_servo_drive.pdf"}
    rep = sync(store, FakeProvider(), FolderSource(docs), settings, retry_failed=True)
    assert set(rep.added) == {"nordic_gx40_gripper.pdf", "nordic_sd200_servo_drive.pdf"}


def test_failed_update_keeps_previous_version(indexed, docs, settings):
    time.sleep(0.01)
    _price_list(docs / "pricing" / "bolt_brothers_quote_q4.pdf", "Bolt Brothers Ltd", "Nordic Motion reseller list",
                [("BB-1", "Thing", 1.0, "INR", "piece", 1)])
    rep = sync(indexed, FakeProvider(fail_on="Nordic Motion"), FolderSource(docs), settings)
    assert "bolt_brothers_quote_q4.pdf" in rep.failed
    doc = indexed.get_document(FolderSource(docs).name, "pricing/bolt_brothers_quote_q4.pdf")
    assert doc["status"] == "ok" and doc["error"].startswith("update failed, previous version kept")
    assert indexed.db.execute("SELECT price FROM line_items WHERE sku='BB-830-Z'").fetchone()[0] == 11.20


def test_embedding_models_are_never_mixed(indexed, docs, settings):
    class Other(FakeProvider):
        embedding_id = "openai:text-embedding-3-small"
    with pytest.raises(EmbeddingMismatch):
        sync(indexed, Other(), FolderSource(docs), settings)


def test_unreadable_pdf_is_an_error_not_a_crash(store, provider, docs, settings):
    (docs / "pricing" / "broken.pdf").write_bytes(b"not a pdf at all")
    rep = sync(store, provider, FolderSource(docs), settings)
    assert "broken.pdf" in rep.failed and "could not read PDF" in rep.failed["broken.pdf"]
    assert len(rep.added) == 6


def test_read_pages_handles_multi_page(docs):
    assert len(read_pages(docs / "pricing" / "acme_fasteners_pricelist_2026.pdf")) == 3


def test_second_connection_sees_new_vectors(store, provider, docs, settings, tmp_path):
    """The UI's open store must see documents a CLI sync adds through another connection."""
    from integraldb.qa import search_chunks
    from integraldb.store import Store

    ui = Store(settings.db_path)
    sync(store, provider, FolderSource(docs), settings)
    ui.vectors()                                    # warm the UI's cache
    extra = tmp_path / "extra" / "specs"
    extra.mkdir(parents=True)
    from integraldb.demo import _spec_sheet
    _spec_sheet(extra / "zeta.pdf", "Zeta Robotics Ltd", "ZR-9 vacuum cup", "Vacuum cup.",
                [("Suction force", "35 N")], [])
    sync(store, provider, FolderSource(tmp_path / "extra"), settings)
    ids, _ = ui.vectors()
    assert len(ids) == store.db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    hits = search_chunks(ui, provider, "suction force of the vacuum cup")
    assert hits and hits[0]["file"] == "zeta.pdf"
    ui.close()


def test_supplier_keys_in_other_scripts_and_dotted_forms():
    assert supplier_key("株式会社山田") != supplier_key("精工株式会社")      # both used to become ""
    assert supplier_key("Pari S.r.l.") == supplier_key("PARI SRL") == "pari"
    assert supplier_key("Müller GmbH") == supplier_key("MULLER GMBH")


def test_chunks_never_start_or_end_inside_a_row():
    rows = [f"SKU-{i:03d} | thing | {100 + i}.50 | INR" for i in range(80)]
    chunks = [t for _, t in chunk_pages(["\n".join(rows)], 1200, 200)]
    assert len(chunks) > 2 and all(line in rows for t in chunks for line in t.splitlines())
    assert {line for t in chunks for line in t.splitlines()} == set(rows)


def test_dense_chunks_fit_the_embedding_model():
    text = "गुणवत्ता " * 400
    assert max(len(t) for _, t in chunk_pages([text], 1200, 200)) < 1000


def test_partly_scanned_document_is_indexed_and_noted(store, provider, tmp_path, settings):
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_font("Helvetica", size=10)
    for i in range(6):
        pdf.add_page()
        if i == 0:
            pdf.cell(0, 6, "Supplier: Mixed Scans Ltd, delivery within two weeks")
    (tmp_path / "in").mkdir()
    pdf.output(str(tmp_path / "in" / "mixed.pdf"))
    assert pages_without_text(read_pages(tmp_path / "in" / "mixed.pdf")) == [2, 3, 4, 5, 6]
    rep = sync(store, provider, FolderSource(tmp_path / "in"), settings)
    assert rep.added == ["mixed.pdf"] and "5 of 6 pages have no text" in store.documents()[0]["note"]


def test_encrypted_pdf_with_empty_password(tmp_path):
    from fpdf import FPDF
    from fpdf.enums import EncryptionMethod
    pdf = FPDF()
    pdf.set_font("Helvetica", size=10)
    pdf.add_page()
    pdf.cell(0, 6, "readable")
    pdf.set_encryption(owner_password="owner", encryption_method=EncryptionMethod.AES_256)
    pdf.output(str(tmp_path / "e.pdf"))
    assert "readable" in read_pages(tmp_path / "e.pdf")[0]


def item(**kw):
    return LineItem(**{**dict(sku=None, description="Hex bolt", price=None, currency="INR", unit="piece", min_qty=None, page=1), **kw})


def test_only_printed_prices_are_kept():
    pages = [(4, "AF-1 | Hex bolt | 1.234,50 | MOQ 100"), (5, "AF-2 | Hex bolt | on request")]
    kept, dropped = check_items([
        item(sku="AF-1", price=1234.5, min_qty=100, page=9),       # wrong page: corrected
        item(sku="AF-1", price=1234.5, min_qty=100, page=4),       # the same row again
        item(sku="AF-2", price=0, min_qty=7, page=5),              # "on request" is not free; 7 isn't printed
        item(sku="AF-X", price=1234.5),                            # misread part number: not shown as one
        item(sku="AF-1", price=99.0),                              # invented price
        item(description="Titanium flange", price=1234.5),         # invented item
    ], pages)
    assert dropped == 2
    assert [(r.sku, r.price, r.min_qty, r.page) for r in kept] == [
        ("AF-1", 1234.5, 100, 4), ("AF-2", None, None, 5), (None, 1234.5, None, 4)]


def test_a_product_continued_on_the_next_page_keeps_all_specs():
    def part(supplier, *specs):
        return Extraction(supplier_name=supplier, document_type="spec_sheet", line_items=[], products=[
            Product(name="SD200", category=None, highlights=[], page=1, specs=[Spec(name=n, value="1") for n in specs])])
    ex = merge_extractions([part("N/A", "torque"), part("Nordic", "torque", "voltage"), part("Customer", "weight"), part("Customer")])
    assert [s.name for s in ex.products[0].specs] == ["torque", "voltage", "weight"] and ex.supplier_name == "Nordic"


class SmallContext(FakeProvider):
    """Can only return five rows per request, like a small context."""
    def extract(self, pages, folder_hint, header=""):
        ex = super().extract(pages, folder_hint, header)
        if len(ex.line_items) > 5:
            raise OutputError("reply is incomplete (done_reason='length')")
        return ex


def test_pages_too_long_for_the_model_are_split_without_losing_rows(store, docs, settings):
    prov = SmallContext()
    rep = sync(store, prov, FolderSource(docs), settings)
    assert not rep.failed and store.stats()["line_items"] == 47 and store.stats()["suppliers"] == 4


def test_invented_supplier_and_price_are_reported(store, docs, settings):
    class Inventive(FakeProvider):
        def extract(self, pages, folder_hint, header=""):
            ex = super().extract(pages, folder_hint, header)
            ex.supplier_name = "Globex Corporation"
            if ex.line_items:
                ex.line_items[0].price = 777.77
            return ex
    rep = sync(store, Inventive(), FolderSource(docs), settings)
    assert store.suppliers() == []
    assert "Globex" in rep.notes["bolt_brothers_quote_q4.pdf"] and "1 extracted price row" in rep.notes["bolt_brothers_quote_q4.pdf"]
    assert store.db.execute("SELECT count(*) FROM line_items WHERE price=777.77").fetchone()[0] == 0


def test_an_unavailable_model_stops_the_sync_without_using_up_retries(store, docs, settings):
    class Down(FakeProvider):
        def extract(self, *a, **kw):
            raise ProviderUnavailable("can't reach Ollama")
    for _ in range(settings.max_attempts + 1):
        with pytest.raises(ProviderUnavailable):
            sync(store, Down(), FolderSource(docs), settings)
    assert all(d["attempts"] == 0 and not d["error"] for d in store.documents())
    assert store.stats()["embedding_model"] is None      # and nothing is tied to that model yet
    assert len(sync(store, FakeProvider(), FolderSource(docs), settings).added) == 6


def test_an_empty_source_does_not_wipe_the_index(indexed, provider, docs, settings):
    for f in docs.rglob("*.pdf"):
        f.unlink()
    with pytest.raises(EmptySource, match="--allow-empty"):
        sync(indexed, provider, FolderSource(docs), settings)
    assert indexed.stats()["line_items"] == 47
    assert len(sync(indexed, provider, FolderSource(docs), settings, allow_empty=True).removed) == 7


def test_database_from_the_previous_version_opens(tmp_path):
    import sqlite3
    db = sqlite3.connect(tmp_path / "old.sqlite")
    db.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, source TEXT, source_id TEXT, name TEXT, folder TEXT, "
               "status TEXT, error TEXT, UNIQUE (source, source_id))")
    db.close()
    s = Store(tmp_path / "old.sqlite")
    s.upsert_document("x", "y", name="n", note="fine")
    assert s.documents()[0]["note"] == "fine"
    s.close()


class BadPages(FakeProvider):
    def __init__(self, *pages):
        super().__init__()
        self.pages = pages

    def extract(self, pages, folder_hint, header=""):
        if pages[0][0] in self.pages:
            raise ProviderError("Ollama did not finish within 900 s")
        return super().extract(pages, folder_hint, header)


def test_one_bad_page_does_not_cost_the_document(store, docs, settings):
    only = docs / "one"
    only.mkdir()
    (docs / "pricing" / "acme_fasteners_pricelist_2026.pdf").rename(only / "acme.pdf")
    src = FolderSource(only)
    rep = sync(store, BadPages(2), src, settings)
    assert rep.added == ["acme.pdf"] and "page(s) 2 (Ollama did not finish" in rep.notes["acme.pdf"]
    rows = store.stats()["line_items"]
    assert 0 < rows < 41 and {p for p, in store.db.execute("SELECT DISTINCT page FROM chunks")} == {1, 2, 3}
    assert sync(store, FakeProvider(), src, settings).unchanged == ["acme.pdf"]
    assert sync(store, FakeProvider(), src, settings, retry_failed=True).updated == ["acme.pdf"]
    assert store.stats()["line_items"] == 41 and store.documents()[0]["note"] is None


def test_a_document_where_every_page_fails_is_a_failure(store, docs, settings):
    rep = sync(store, BadPages(1, 2, 3), FolderSource(docs), settings)
    assert len(rep.failed) == 6 and store.stats()["line_items"] == 0


def test_a_model_pinned_without_any_content_does_not_block(store, provider, docs, settings):
    store.db.execute("INSERT INTO meta VALUES ('embedding_model', 'openai:text-embedding-3-small')")
    store.db.commit()
    assert not sync(store, provider, FolderSource(docs), settings).failed
    assert store.stats()["embedding_model"] == provider.embedding_id
