"""IntegralDB web app (Streamlit). Run with `integraldb ui`; it binds to 127.0.0.1 only."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from integraldb.config import Settings
from integraldb.ingest import sync
from integraldb.providers import make_provider
from integraldb.qa import ask
from integraldb.simready import build, parts_in, read_datasheets
from integraldb.sources import DriveSource, FolderSource
from integraldb.store import Store, attention
from integraldb.text import plain

st.set_page_config(page_title="IntegralDB", layout="wide")


def run_sync(source) -> None:
    with st.status("Syncing (a local model needs a while per page)", expanded=True) as box:
        line = st.empty()
        try:
            rep = sync(store, provider, source(), settings, progress=lambda m: line.text(m))
        except Exception as exc:  # noqa: BLE001
            box.update(label="Sync stopped", state="error")
            st.error(plain(str(exc)))
            return
        box.update(label=f"Sync: {rep.summary()}", state="complete")
        for name, why in {**rep.failed, **rep.notes}.items():
            st.text(f"{name}: {why}")


@st.cache_resource
def resources():
    s = Settings()
    return s, Store(s.db_path), make_provider(s)


try:
    settings, store, provider = resources()
except Exception as exc:  # noqa: BLE001
    st.error(plain(f"Could not start: {exc}"))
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
    if provider.name == "ollama":
        st.caption(f"Models: `{settings.generation_model}`, `{settings.embedding_model}` at `{settings.ollama_host}`")
    if provider.name == "fake":
        st.warning("Offline fake provider: answers restate the top sources and are not model-written.")

    problems = [(d["name"], why) for d in store.documents() if (why := attention(d))]
    if problems:
        with st.expander(f"Needs attention ({len(problems)})", expanded=True):
            for name, why in problems:
                st.markdown(f"**{plain(name)}**: {plain(why)}")

    st.subheader("Sync")
    folder = st.text_input("Local folder", placeholder="D:/supplier-docs")
    cols = st.columns(2)
    if cols[0].button("Sync folder", disabled=not folder):
        run_sync(lambda: FolderSource(folder))
    if cols[1].button("Sync Drive", disabled=not settings.drive_folders):
        run_sync(lambda: DriveSource(settings.google_service_account_file, settings.drive_folder_map()))

st.title("IntegralDB")
view = st.radio("View", ["Ask", "Datasheet to simulation"], horizontal=True, label_visibility="collapsed")


def simulation_view() -> None:
    st.caption("Turns a datasheet into a MuJoCo joint. No AI model is used, and unclear values are left out, never guessed.")
    path = st.text_input("Datasheet PDF, or a folder of them", placeholder="D:/supplier-docs/gears.pdf", key="sheet")
    if not path.strip():
        st.info("For an example, run `integraldb demo` once and enter `data/demo-datasheet/nordic_gx_gear_units.pdf`.")
        return
    try:
        sheets = read_datasheets(path.strip().strip('"'))
    except Exception as exc:  # noqa: BLE001
        st.error(plain(f"Could not read it: {exc}"))
        return
    choices = [(name, part) for name, (facts, _) in sheets.items() for part in parts_in(facts)]
    if choices:
        name, part = st.selectbox("Part", choices, format_func=lambda c: f"{c[1]}  ({c[0]})")
        side = st.radio("The printed inertia is felt at the gearbox", ["input", "output"], horizontal=True)
        sim = build(sheets[name][0], part, name, side)
        left, right = st.columns(2)
        with left:
            st.subheader("What the datasheet says")
            st.dataframe(pd.DataFrame([{"Value": k.replace("_", " "), "Printed": f.printed, "Page": f.page, "Line": f.line}
                                       for k, f in sim.facts.items()]), hide_index=True, width="stretch")
            for m in sim.missing:
                st.warning(plain(f"Not printed: {m}"))
            for n in sim.notes:
                st.warning(plain(f"Check: {n}"))
        with right:
            st.subheader("What the simulator gets")
            for d in sim.derived:
                st.text(d)
            st.download_button("Download MuJoCo file", sim.mjcf, file_name=f"{part}.xml", mime="application/xml")
            st.code(sim.mjcf, language="xml")
    else:
        st.warning("No physical values were found in this datasheet.")
    unused = [{"Document": n, "Page": p.page, "Line": p.line, "Why not": p.reason} for n, (_, ps) in sheets.items() for p in ps]
    if unused:
        st.subheader("Seen but not used")
        st.dataframe(pd.DataFrame(unused), hide_index=True, width="stretch")


if view != "Ask":
    simulation_view()
    st.stop()

st.caption("Ask about supplier prices, quantities and specs. Every fact is cited to a document and page.")

examples = ["Who sells the M8 x 30 hex bolt cheapest?", "What is the rated torque of the SD200 servo drive?",
            "What is the minimum order quantity for KX-220 bearings?"]
ex_cols = st.columns(len(examples))
for col, ex in zip(ex_cols, examples):
    if col.button(ex, width="stretch"):
        st.session_state["q"] = ex

with st.form("ask"):
    q = st.text_input("Question", key="q")
    go = st.form_submit_button("Ask")

if go and q.strip():
    with st.spinner("Searching…"):
        try:
            a = ask(store, provider, q)
        except Exception as exc:  # noqa: BLE001
            st.error(plain(str(exc)))
            st.stop()
    if a.warning:
        st.warning(plain(a.warning))
    st.markdown(plain(a.text))
    if a.price_note and not a.items:
        st.info(plain(a.price_note))

    if a.items:
        st.subheader("Matching price-list rows")
        if a.price_note:
            st.info(plain(a.price_note))
        st.caption("Extracted from the PDFs; each price was found on the page shown. Open the page before ordering.")
        st.dataframe(pd.DataFrame([{
            "Supplier": r["supplier"], "SKU": r["sku"], "Description": r["description"], "Price": r["price"],
            "Currency": r["currency"], "Unit": r["unit"], "Min. qty": r["min_qty"],
            "Document": r["file"], "Page": r["page"]} for r in a.items]), hide_index=True, width="stretch")

    if a.sources:
        st.subheader("Sources")
        cited = {s.label for s in a.cited}
        for s in a.sources:
            mark = "✓ cited · " if s.label in cited else ""
            with st.expander(f"[{s.label}] {mark}{plain(s.file)}, page {s.page or '?'}"):
                st.text(s.text)
