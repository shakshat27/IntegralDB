"""IntegralDB web app (Streamlit). Run with `integraldb ui`; it binds to 127.0.0.1 only."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from integraldb.config import Settings
from integraldb.ingest import sync
from integraldb.providers import make_provider
from integraldb.qa import ask
from integraldb.sources import DriveSource, FolderSource
from integraldb.store import Store

st.set_page_config(page_title="IntegralDB", layout="wide")


@st.cache_resource
def resources():
    s = Settings()
    return s, Store(s.db_path), make_provider(s)


try:
    settings, store, provider = resources()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not start: {exc}")
    st.stop()

with st.sidebar:
    st.header("Knowledge base")
    stats = store.stats()
    docs = stats["documents"]
    c1, c2 = st.columns(2)
    c1.metric("Documents", sum(docs.values()))
    c2.metric("Suppliers", stats["suppliers"])
    c1.metric("Price rows", stats["line_items"])
    c2.metric("Products", stats["products"])
    st.caption(f"Provider: **{provider.name}** · database `{settings.db_path}`")
    if provider.name == "fake":
        st.warning("Offline fake provider: answers restate the top sources and are not model-written.")

    attention = [d for d in store.documents() if d["status"] != "ok" or d["error"]]
    if attention:
        with st.expander(f"Needs attention ({len(attention)})", expanded=True):
            for d in attention:
                why = d["error"] or "no text layer (scanned PDF); OCR it to make it searchable"
                st.markdown(f"**{d['name']}**: {why}")

    st.subheader("Sync")
    folder = st.text_input("Local folder", placeholder="D:/supplier-docs")
    cols = st.columns(2)
    if cols[0].button("Sync folder", disabled=not folder):
        with st.spinner("Syncing…"):
            try:
                rep = sync(store, provider, FolderSource(folder), settings)
                st.success(rep.summary())
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
    if cols[1].button("Sync Drive", disabled=not settings.drive_folders):
        with st.spinner("Syncing Google Drive…"):
            try:
                src = DriveSource(settings.google_service_account_file, settings.drive_folder_map())
                st.success(sync(store, provider, src, settings).summary())
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

st.title("IntegralDB")
st.caption("Ask about supplier prices, quantities and specs. Every fact is cited to a document and page.")

examples = ["Who sells the M8 x 30 hex bolt cheapest?", "What is the rated torque of the SD200 servo drive?",
            "What is the minimum order quantity for KX-220 bearings?"]
ex_cols = st.columns(len(examples))
for col, ex in zip(ex_cols, examples):
    if col.button(ex, use_container_width=True):
        st.session_state["q"] = ex

with st.form("ask"):
    q = st.text_input("Question", key="q")
    go = st.form_submit_button("Ask")

if go and q.strip():
    with st.spinner("Searching…"):
        try:
            a = ask(store, provider, q)
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
    if not a.grounded:
        st.warning("This answer doesn't cite the documents correctly"
                   + (f" (unknown {', '.join(a.invalid_citations)})" if a.invalid_citations else "")
                   + ". Check the sources below before relying on it.")
    st.markdown(a.text)

    if a.items:
        st.subheader("Matching price-list rows (straight from the database)")
        if a.price_note:
            st.info(a.price_note)
        st.dataframe(pd.DataFrame([{
            "Supplier": r["supplier"], "SKU": r["sku"], "Description": r["description"], "Price": r["price"],
            "Currency": r["currency"], "Unit": r["unit"], "Min. qty": r["min_qty"],
            "Document": r["file"], "Page": r["page"]} for r in a.items]), hide_index=True, use_container_width=True)

    if a.sources:
        st.subheader("Sources")
        cited = {s.label for s in a.cited}
        for s in a.sources:
            mark = "✓ cited · " if s.label in cited else ""
            with st.expander(f"[{s.label}] {mark}{s.file}, page {s.page or '?'}"):
                st.text(s.text)
