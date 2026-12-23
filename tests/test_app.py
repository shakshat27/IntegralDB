"""The command line and the web app, end to end with the fake provider."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import integraldb.ollama
from integraldb.cli import app
from integraldb.text import plain


def run(*args):
    return CliRunner().invoke(app, list(args))


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("INTEGRALDB_PROVIDER", "fake")
    monkeypatch.setenv("INTEGRALDB_DATA_DIR", str(tmp_path / "data"))


def test_cli_sync_ask_status_reindex(fake, docs):
    r = run("sync", "--folder", str(docs))
    assert r.exit_code == 0 and "6 added" in r.output
    r = run("ask", "price of KX220")
    assert r.exit_code == 0 and "245.00" in r.output and "acme_bearings_addendum.pdf p.1" in r.output
    assert "old_relay_scan.pdf: no text layer" in run("status").output
    assert run("reindex").exit_code == 0
    assert "line_items: 0" in run("status").output


def test_cli_eval(monkeypatch):
    r = run("eval")
    assert r.exit_code == 0 and "10/10 passed" in r.output
    monkeypatch.undo()       # eval sets INTEGRALDB_DATA_DIR for its own process


def test_cli_reports_problems_in_one_line(docs, monkeypatch):
    def refuse(self, path, body):
        raise integraldb.ollama.ProviderUnavailable("can't reach Ollama at http://127.0.0.1:11434.")
    monkeypatch.setattr(integraldb.ollama.OllamaProvider, "_post", refuse)
    r = run("sync", "--folder", str(docs))
    assert r.exit_code == 1 and "error: can't reach Ollama" in r.output and isinstance(r.exception, SystemExit)
    assert run("sync", "--folder", "no-such-folder").exit_code == 1


def test_web_app(fake, docs):
    testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    st.cache_resource.clear()
    assert run("sync", "--folder", str(docs)).exit_code == 0
    at = testing.AppTest.from_file(str(Path(integraldb.ollama.__file__).with_name("webapp.py")), default_timeout=60).run()
    assert not at.exception, at.exception
    at.text_input(key="q").set_value("Who sells the M8x30 hex bolt cheapest?")
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception and list(at.dataframe[0].value["SKU"]) == ["BB-830-Z", "AF-HB-0830", "RS-8x30-8.8"]
    at.sidebar.text_input[0].set_value(str(docs)).run()
    next(b for b in at.button if b.label == "Sync folder").click().run()
    assert not at.exception and "7 unchanged" in at.sidebar.status[0].label
    st.cache_resource.clear()


def test_web_text_is_shown_as_written():
    assert plain("$12 ![x](http://e/?q=1) <b>") == r"\$12 \!\[x\]\(http\://e/?q=1\) \<b\>"


def test_web_datasheet_view(fake, tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st

    from integraldb.demo import make_demo_datasheet

    st.cache_resource.clear()
    sheet = make_demo_datasheet(tmp_path / "docs")
    at = testing.AppTest.from_file(str(Path(integraldb.ollama.__file__).with_name("webapp.py")), default_timeout=60).run()
    at.radio[0].set_value("Datasheet to simulation").run()
    assert not at.exception and at.info
    at.text_input(key="sheet").set_value(str(sheet)).run()
    assert not at.exception and not at.error
    assert any("<mujoco" in c.value for c in at.code)
    at.text_input(key="sheet").set_value(str(tmp_path / "none.pdf")).run()
    assert not at.exception and at.error
    st.cache_resource.clear()
