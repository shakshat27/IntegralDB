import time

import pytest

from integraldb.demo import ACME, ACME_ALT, _price_list
from integraldb.ingest import sync
from integraldb.pdf import chunk_pages, read_pages
from integraldb.providers import FakeProvider
from integraldb.sources import FolderSource
from integraldb.store import EmbeddingMismatch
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
