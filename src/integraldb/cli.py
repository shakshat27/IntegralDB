"""integraldb command line."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer

from .config import Settings
from .ingest import sync as run_sync
from .providers import make_provider
from .sources import DriveSource, FolderSource
from .store import Store

app = typer.Typer(help="Supplier knowledge base: sync documents, ask sourcing questions with citations.",
                  no_args_is_help=True, add_completion=False)
ProviderOpt = typer.Option(None, "--provider", "-p", help="openai or fake (default: INTEGRALDB_PROVIDER)")


def _ctx(provider: Optional[str]):
    s = Settings()
    return s, Store(s.db_path), make_provider(s, provider)


@app.command()
def sync(folder: Optional[Path] = typer.Option(None, help="Sync PDFs from this local folder"),
         drive: bool = typer.Option(False, help="Sync the Google Drive folders in INTEGRALDB_DRIVE_FOLDERS"),
         retry_failed: bool = typer.Option(False, help="Retry documents that failed too often"),
         limit: Optional[int] = typer.Option(None, help="Process at most this many new/changed files"),
         provider: Optional[str] = ProviderOpt) -> None:
    """Add new and changed documents, remove deleted ones."""
    if bool(folder) == drive:
        raise typer.BadParameter("give exactly one of --folder PATH or --drive")
    s, store, prov = _ctx(provider)
    src = FolderSource(folder) if folder else DriveSource(s.google_service_account_file, s.drive_folder_map())
    rep = run_sync(store, prov, src, s, retry_failed=retry_failed, limit=limit, progress=typer.echo)
    typer.echo(f"sync: {rep.summary()}")
    for name, err in rep.failed.items():
        typer.secho(f"  failed {name}: {err}", fg="red")
    for name in rep.needs_ocr:
        typer.secho(f"  {name}: no text layer (scanned); OCR it first to make it searchable", fg="yellow")


@app.command()
def ask(question: str, provider: Optional[str] = ProviderOpt) -> None:
    """Ask a sourcing question."""
    _, store, prov = _ctx(provider)
    a = __import__("integraldb.qa", fromlist=["ask"]).ask(store, prov, question)
    typer.echo(a.text)
    if a.price_note:
        typer.secho(f"note: {a.price_note}", fg="yellow")
    if not a.grounded:
        typer.secho("warning: this answer does not cite the documents correctly; check the sources", fg="yellow")
    for src in a.cited:
        typer.echo(f"  [{src.label}] {src.file} p.{src.page}")


@app.command()
def status() -> None:
    """What's indexed, and what needs attention."""
    s = Settings()
    store = Store(s.db_path)
    st = store.stats()
    typer.echo(f"database: {s.db_path}")
    for k, v in st.items():
        typer.echo(f"  {k}: {v}")
    for d in store.documents():
        if d["status"] != "ok" or d["error"]:
            typer.echo(f"  [{d['status']}] {d['name']}: {d['error'] or 'no text layer (scanned)'}")


@app.command()
def demo(provider: str = typer.Option("fake", "--provider", "-p"),
         docs: Path = typer.Option(Path("data/demo-docs"), help="Where to write the synthetic PDFs")) -> None:
    """Write synthetic supplier PDFs and index them (free with the default fake provider)."""
    from .demo import make_demo_docs

    # always its own database: synthetic suppliers must never land in a real one
    os.environ["INTEGRALDB_DATA_DIR"] = f"data/demo-{provider}"
    make_demo_docs(docs)
    s, store, prov = _ctx(provider)
    rep = run_sync(store, prov, FolderSource(docs), s, progress=typer.echo)
    typer.echo(f"demo indexed into {s.db_path}: {rep.summary()}")
    typer.echo(f'try:  $env:INTEGRALDB_DATA_DIR="{s.data_dir}"; integraldb ask "Who sells the M8 x 30 hex bolt cheapest?" -p {provider}')


@app.command("eval")
def evaluate(provider: str = typer.Option("fake", "--provider", "-p")) -> None:
    """Run the eval over the synthetic documents (builds them if needed). Exit code 1 if any case fails."""
    from .demo import make_demo_docs
    from .evals import run_eval, summary

    data = Path(f"data/eval-{provider}")
    os.environ["INTEGRALDB_DATA_DIR"] = str(data)
    docs = make_demo_docs(data / "docs")
    s, store, prov = _ctx(provider)
    run_sync(store, prov, FolderSource(docs), s)
    results = run_eval(store, prov)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        typer.echo(f"{mark} {r.id}: retrieved={r.retrieved} answered={r.answered} cited={r.cited}")
        if not r.passed:
            typer.echo("     " + r.answer.replace("\n", "\n     "))
    typer.echo(summary(results))
    raise typer.Exit(0 if all(r.passed for r in results) else 1)


@app.command()
def reindex(provider: Optional[str] = ProviderOpt) -> None:
    """Forget all extracted content so the next sync rebuilds it (e.g. after changing embedding model)."""
    s = Settings()
    store = Store(s.db_path)
    with store.db:
        store.db.execute("DELETE FROM documents")
        store.db.execute("DELETE FROM suppliers")
        store.db.execute("DELETE FROM meta WHERE k='embedding_model'")
    typer.echo("cleared; run `integraldb sync` again")


@app.command()
def ui(port: int = 8501) -> None:
    """Open the web app on http://localhost:<port> (local only)."""
    app_path = Path(__file__).with_name("webapp.py")
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path),
                                      "--server.address", "127.0.0.1", "--server.port", str(port),
                                      "--browser.gatherUsageStats", "false"]))
