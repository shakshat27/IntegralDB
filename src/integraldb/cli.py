"""integraldb command line."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer

from .config import Settings
from .ingest import EmptySource
from .ingest import sync as run_sync
from .providers import ProviderError, make_provider
from .qa import ask as answer_question
from .sources import DriveSource, FolderSource
from .store import EmbeddingMismatch, Store, attention


class _Cli(typer.core.TyperGroup):
    """Problems the user can fix are one red line and exit code 1, not a traceback."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (ProviderError, EmbeddingMismatch, EmptySource, FileNotFoundError, ValueError) as exc:
            typer.secho(f"error: {exc}", fg="red", err=True)
            raise typer.Exit(1) from exc


app = typer.Typer(cls=_Cli, help="Supplier knowledge base: sync documents, ask sourcing questions with citations.",
                  no_args_is_help=True, add_completion=False)
ProviderOpt = typer.Option(None, "--provider", "-p", help="ollama or fake (default: INTEGRALDB_PROVIDER)")


@app.callback()
def main() -> None:
    # supplier documents contain characters (rupee sign, CJK) that a redirected Windows console can't encode
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def _ctx(provider: Optional[str]):
    s = Settings()
    return s, Store(s.db_path), make_provider(s, provider)


@app.command()
def sync(folder: Optional[Path] = typer.Option(None, help="Sync PDFs from this local folder"),
         drive: bool = typer.Option(False, help="Sync the Google Drive folders in INTEGRALDB_DRIVE_FOLDERS"),
         retry_failed: bool = typer.Option(False, help="Retry documents that failed too often"),
         allow_empty: bool = typer.Option(False, help="If the source lists no PDFs, remove all its documents"),
         limit: Optional[int] = typer.Option(None, help="Process at most this many new/changed files"),
         provider: Optional[str] = ProviderOpt) -> None:
    """Add new and changed documents, remove deleted ones."""
    if bool(folder) == drive:
        raise typer.BadParameter("give exactly one of --folder PATH or --drive")
    s, store, prov = _ctx(provider)
    src = FolderSource(folder) if folder else DriveSource(s.google_service_account_file, s.drive_folder_map())
    rep = run_sync(store, prov, src, s, retry_failed=retry_failed, allow_empty=allow_empty, limit=limit, progress=typer.echo)
    typer.echo(f"sync: {rep.summary()}")
    for name, err in rep.failed.items():
        typer.secho(f"  failed {name}: {err}", fg="red")
    for name, note in rep.notes.items():
        typer.secho(f"  {name}: {note}", fg="yellow")
    for name in rep.needs_ocr:
        typer.secho(f"  {name}: no text layer (scanned); OCR it first to make it searchable", fg="yellow")


@app.command()
def ask(question: str, provider: Optional[str] = ProviderOpt) -> None:
    """Ask a sourcing question."""
    _, store, prov = _ctx(provider)
    a = answer_question(store, prov, question)
    typer.echo(a.text)
    if a.price_note:
        typer.secho(f"note: {a.price_note}", fg="yellow")
    if a.warning:
        typer.secho(f"warning: {a.warning}", fg="yellow")
    for src in a.cited or (a.sources if a.warning else []):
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
        if why := attention(d):
            typer.echo(f"  [{d['status']}] {d['name']}: {why}")


@app.command()
def demo(provider: str = typer.Option("fake", "--provider", "-p"),
         docs: Path = typer.Option(Path("data/demo-docs"), help="Where to write the synthetic PDFs")) -> None:
    """Write synthetic supplier PDFs and index them (free with the default fake provider)."""
    from .demo import make_demo_datasheet, make_demo_docs

    # always its own database: synthetic suppliers must never land in a real one
    os.environ["INTEGRALDB_DATA_DIR"] = f"data/demo-{provider}"
    make_demo_docs(docs)
    s, store, prov = _ctx(provider)
    rep = run_sync(store, prov, FolderSource(docs), s, progress=typer.echo)
    typer.echo(f"demo indexed into {s.db_path}: {rep.summary()}")
    sheet = make_demo_datasheet("data/demo-datasheet")
    typer.echo(f'try:  integraldb simready {sheet} --part GX-17')
    typer.echo(f'try:  $env:INTEGRALDB_DATA_DIR="{s.data_dir}"; integraldb ask "Who sells the M8 x 30 hex bolt cheapest?" -p {provider}')


@app.command("eval")
def evaluate(provider: str = typer.Option("fake", "--provider", "-p")) -> None:
    """Run the eval over the synthetic documents (builds them if needed). Exit code 1 if any case fails."""
    from .demo import make_demo_docs
    from .evals import run_eval, summary

    data = Path(f"data/eval-{provider}")
    os.environ["INTEGRALDB_DATA_DIR"] = str(data)
    docs = make_demo_docs(data / "docs")
    # always a fresh index: the point is to measure extraction with the current models
    Settings().db_path.unlink(missing_ok=True)
    s, store, prov = _ctx(provider)
    rep = run_sync(store, prov, FolderSource(docs), s, progress=typer.echo)
    for name, err in rep.failed.items():
        typer.secho(f"  failed {name}: {err}", fg="red")
    results = run_eval(store, prov)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        typer.echo(f"{mark} {r.id}: retrieved={r.retrieved} answered={r.answered} cited={r.cited}")
        if not r.passed:
            typer.echo("     " + r.answer.replace("\n", "\n     "))
    typer.echo(summary(results))
    raise typer.Exit(0 if all(r.passed for r in results) else 1)


@app.command()
def simready(source: Path = typer.Argument(..., help="A datasheet PDF, or a folder of them"),
             part: Optional[str] = typer.Option(None, help="Model name as printed; leave out to list what was found"),
             out: Path = typer.Option(Path("data/simready"), help="Where to write the simulation file and its sources"),
             inertia_side: str = typer.Option("input", help="input or output: where the printed inertia is felt"),
             ) -> None:
    """Turn a datasheet into a MuJoCo joint in which every number is cited to its page (no model needed)."""
    from .simready import build, parts_in, read_datasheets, write

    if inertia_side not in ("input", "output"):
        raise typer.BadParameter("--inertia-side must be input or output")
    found = False
    for name, (facts, problems) in read_datasheets(source).items():
        for p in parts_in(facts):
            if part and p.casefold() != part.casefold():
                continue
            found = True
            sim = build(facts, p, name, inertia_side)
            if not part:
                typer.echo(f"{p}  ({name}): {', '.join(sim.facts)}")
                continue
            x, j = write(sim, out)
            typer.echo(f"wrote {x} and {j}")
            for line in sim.derived:
                typer.echo(f"  {line}")
            for m in sim.missing:
                typer.secho(f"  not printed: {m}", fg="yellow")
            for n in sim.notes:
                typer.secho(f"  check: {n}", fg="yellow")
        for pr in problems:
            typer.secho(f"  not used, {name} p.{pr.page}: {pr.line!r} ({pr.reason})", fg="yellow")
    if not found:
        raise ValueError(f"no physical values found for {part!r}" if part else "no parts with physical values found")


@app.command()
def reindex() -> None:
    """Forget all extracted content so the next sync rebuilds it (e.g. after changing a model)."""
    Store(Settings().db_path).clear()
    typer.echo("cleared; run `integraldb sync` again")


@app.command()
def ui(port: int = 8501) -> None:
    """Open the web app on http://localhost:<port> (local only)."""
    app_path = Path(__file__).with_name("webapp.py")
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path),
                                      "--server.address", "127.0.0.1", "--server.port", str(port),
                                      "--browser.gatherUsageStats", "false"]))
