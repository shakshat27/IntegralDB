# IntegralDB

Ask questions about your supplier price lists, quotations and spec sheets, and get answers **cited to the document and page**. For example: *"Who sells the M8 x 30 hex bolt cheapest?"*

It reads PDFs from a folder or Google Drive, pulls out every priced row and spec, and keeps everything in one SQLite file on your machine. The AI runs locally through [Ollama](https://ollama.com), so there is no API key.

## Start it

*Already installed? Go to [Start it again later](#start-it-again-later).*

You need Python 3.10 or later. Commands are for Windows PowerShell; on macOS or Linux use `.venv/bin/` instead of `.venv\Scripts\`.

**1. Install (once)**

```powershell
git clone https://github.com/shakshat27/IntegralDB.git
cd IntegralDB
python -m venv .venv
.venv\Scripts\pip install -e ".[ui,dev]"
```

**2. Try the demo.** It uses made-up supplier PDFs and needs no AI model.

```powershell
.venv\Scripts\integraldb demo
$env:INTEGRALDB_DATA_DIR = "data/demo-fake"
$env:INTEGRALDB_PROVIDER = "fake"
.venv\Scripts\integraldb ui
```

Open <http://127.0.0.1:8501>, pick a sample question and press **Ask**. Press Ctrl+C in the terminal to stop.

The demo's "fake" provider only repeats the best-matching sources. Written answers need a model (next section).

## Use it with your own documents

**1. Install [Ollama](https://ollama.com/download)**, start it, and download the two models (about 6 GB):

```powershell
ollama pull qwen3:8b
ollama pull embeddinggemma:300m
```

**2. Leave demo mode**, if you ran the demo in this terminal:

```powershell
Remove-Item Env:INTEGRALDB_DATA_DIR, Env:INTEGRALDB_PROVIDER
```

**3. Read in your PDFs and open the app:**

```powershell
.venv\Scripts\integraldb sync --folder "D:\supplier-docs"
.venv\Scripts\integraldb status
.venv\Scripts\integraldb ui
```

The first sync is slow, because the model reads one page at a time. You can stop it and run it again later: finished documents are kept. Run `sync` again whenever your files change.

**From Google Drive instead of a folder:** share the Drive folders with a Google service account (read access), then:

```powershell
$env:GOOGLE_SERVICE_ACCOUNT_FILE = "C:\keys\integraldb-sa.json"
$env:INTEGRALDB_DRIVE_FOLDERS = "pricing=<folder id>,specs=<folder id>"
.venv\Scripts\integraldb sync --drive
```

## Turn a datasheet into a simulation part

This needs no AI model. In the web app, choose **Datasheet to simulation** at the top and enter the path of a PDF. Or use the terminal: list the parts found in a PDF or a folder of PDFs, then export one:

```powershell
.venv\Scripts\integraldb simready "D:\supplier-docs\gears.pdf"
.venv\Scripts\integraldb simready "D:\supplier-docs\gears.pdf" --part GX-17
```

You get a [MuJoCo](https://mujoco.org) joint (`GX-17.xml`) and a file with the page and printed line behind every number, both in `data\simready`. Values that are unclear are listed and left out, never guessed. `integraldb demo` makes a sample datasheet to try it on.

To open the result in the MuJoCo viewer:

```powershell
.venv\Scripts\pip install -e ".[sim]"
.venv\Scripts\python -m mujoco.viewer --mjcf=data/simready/GX-17.xml
```

## Start it again later

Open a terminal in the `IntegralDB` folder. Nothing needs installing again.

**Your own documents** (start Ollama first):

```powershell
.venv\Scripts\integraldb ui
```

**The demo:**

```powershell
$env:INTEGRALDB_DATA_DIR = "data/demo-fake"
$env:INTEGRALDB_PROVIDER = "fake"
.venv\Scripts\integraldb ui
```

Open <http://127.0.0.1:8501>. **To stop**, press Ctrl+C in the terminal.

## If it won't start, or something goes wrong

| Problem | Fix |
|---|---|
| `python` is not recognized | install Python from [python.org](https://www.python.org/downloads/) with "Add to PATH" ticked, then open a new terminal |
| "The system cannot find the path" or `.venv\Scripts\...` is not recognized | you are in the wrong folder, or step 1 (install) hasn't been done there |
| "Ollama is not running" or a model is missing | start Ollama, then run the `ollama pull` command it shows |
| It refuses an index built with another embedding model | `integraldb reindex`, then sync again |
| A document failed | `integraldb status` shows why; `integraldb sync --folder "..." --retry-failed` tries again |
| A PDF "needs OCR" | it is a scan without text; run it through an OCR tool first |
| Good questions return "not found" | lower `INTEGRALDB_MIN_SIMILARITY` |
| Not enough graphics memory, or too slow | set `INTEGRALDB_GENERATION_MODEL` to `qwen3:4b-instruct` (and pull it) |

## Commands

Put `.venv\Scripts\` in front of `integraldb` commands, for example `.venv\Scripts\integraldb status`. The same goes for the fixes above.

| Command | What it does |
|---|---|
| `integraldb ui` | open the web app (`--port` to change the port) |
| `integraldb ask "..."` | ask from the terminal |
| `integraldb sync` | add new and changed documents, remove deleted ones |
| `integraldb status` | what is indexed, what failed and why, what needs OCR |
| `integraldb simready` | turn a datasheet into a simulation part |
| `integraldb reindex` | clear the index so the next sync rebuilds it |
| `integraldb demo` | build the demo documents |
| `integraldb eval` | run the 10-question check |

## Settings

Set these as environment variables, or as lines in a `.env` file (gitignored).

| Setting | Default | |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | where Ollama runs |
| `INTEGRALDB_GENERATION_MODEL` | `qwen3:8b` | extraction and answers |
| `INTEGRALDB_EMBEDDING_MODEL` | `embeddinggemma:300m` | search; after a change, `reindex` and sync again |
| `INTEGRALDB_NUM_CTX` | `8192` | context size in tokens; larger needs more graphics memory |
| `INTEGRALDB_TIMEOUT` | `900` | seconds one request may take |
| `INTEGRALDB_MIN_SIMILARITY` | per embedding model | how close in meaning a text must be if it shares no word with the question (0 to 1) |
| `INTEGRALDB_ALLOW_CLOUD` | `false` | allow Ollama's cloud models, which send document text to ollama.com |
| `INTEGRALDB_DATA_DIR` | `data` | the database and downloaded copies |
| `INTEGRALDB_PROVIDER` | `ollama` | `ollama` or `fake` |

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

153 tests, with no network and no model.

## Good to know

- **Not yet run with a real model.** The offline check passes 10/10, but that tests search and citations, not how well a model reads your documents.
- **Check the cited page before ordering.** A price is kept only if it is printed on that page, but it could still be attached to the wrong row.
- **Your documents stay on this machine** by default: they live in `data/` (gitignored), and text goes only to the Ollama server you set.
- **The web app has no login.** It only listens on this computer; don't expose it to a network.

What changed recently: [CHANGELOG.md](CHANGELOG.md). How it works, the design decisions and the eval: [docs/details.md](docs/details.md).

MIT licence.
