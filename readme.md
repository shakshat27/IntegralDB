# IntegralDB

A **supplier knowledge base**. Point it at a folder or Google Drive full of supplier price lists, quotations and spec sheets. It extracts every priced row and spec, and answers sourcing questions like *"who sells the M8 x 30 hex bolt cheapest?"* with **every fact cited to a document and page**.

Everything lives in one local SQLite file: no hosted database to lose.

```
 PDFs (folder or Drive)        sync                         SQLite (one file)                  ask
 ┌──────────────────┐   new / changed / deleted    ┌──────────────────────────────┐   ┌───────────────────────────┐
 │ price lists      ├─────────────────────────────►│ documents (status, errors)   │   │ price rows: SQL, matched  │
 │ quotations       │  text per page               │ suppliers (deduplicated)     ├──►│  on the exact item,       │
 │ spec sheets      │  → structured extraction     │ line_items  (every row)      │   │  sorted by price          │
 │ scanned PDFs ──► flagged "needs OCR"            │ products + specs             │   │ text: vector + keyword    │
 └──────────────────┘  → chunks + embeddings       │ chunks + FTS5 + embeddings   │   │  search, fused            │
                                                   └──────────────────────────────┘   │ → answer citing [S1]…     │
                                                                                      │ → citations checked       │
                                                                                      └───────────────────────────┘
```

## Quick start (free, offline)

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[ui,dev]"
.venv\Scripts\integraldb demo                       # writes synthetic supplier PDFs and indexes them
$env:INTEGRALDB_DATA_DIR = "data/demo-fake"; $env:INTEGRALDB_PROVIDER = "fake"
.venv\Scripts\integraldb ask "Who sells the M8 x 30 hex bolt cheapest?"
.venv\Scripts\integraldb ui                         # http://127.0.0.1:8501
```

The demo uses an offline **fake provider**. It parses the synthetic documents with regular expressions and restates the top sources, so the app runs without a model. It proves the plumbing, not the intelligence: real extraction and answers need a model, run locally by Ollama.

## Real use

Everything runs on your own machine through [Ollama](https://ollama.com/download). Install and start it, then pull the two default models once (about 6 GB):

```powershell
ollama pull qwen3:8b                                # extraction and answers, 5.2 GB
ollama pull embeddinggemma:300m                     # search, 0.6 GB

.venv\Scripts\integraldb sync --folder "D:\supplier-docs"
# or Google Drive, via a service account that has read access to the folders:
$env:GOOGLE_SERVICE_ACCOUNT_FILE = "C:\keys\integraldb-sa.json"
$env:INTEGRALDB_DRIVE_FOLDERS = "pricing=<folder id>,specs=<folder id>"
.venv\Scripts\integraldb sync --drive
.venv\Scripts\integraldb status                     # what's indexed, what failed and why, what needs OCR
.venv\Scripts\integraldb ui
```

If you used the quick start in the same window, clear its settings first: `Remove-Item Env:INTEGRALDB_DATA_DIR, Env:INTEGRALDB_PROVIDER`.

Settings are environment variables, or lines in a `.env` file (gitignored):

| Setting | Default | |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | where Ollama runs; `host:port` works too |
| `INTEGRALDB_GENERATION_MODEL` | `qwen3:8b` | extraction and answers. With less than 8 GB of graphics memory try `qwen3:4b-instruct` (2.5 GB) |
| `INTEGRALDB_EMBEDDING_MODEL` | `embeddinggemma:300m` | search. Changing it requires `integraldb reindex` and a new sync |
| `INTEGRALDB_NUM_CTX` | `8192` | context size in tokens. Larger needs more graphics memory; smaller means more, shorter requests |
| `INTEGRALDB_TIMEOUT` | `900` | seconds one request may take |
| `INTEGRALDB_MIN_SIMILARITY` | per embedding model | how close in meaning a text must be if it shares no word with the question (0 to 1) |
| `INTEGRALDB_ALLOW_CLOUD` | `false` | allow Ollama's cloud models; see Privacy |
| `INTEGRALDB_DATA_DIR` | `data` | the SQLite file and downloaded copies |
| `INTEGRALDB_PROVIDER` | `ollama` | `ollama` or `fake` |

A local model reads one page at a time, so the first sync of a large catalogue takes long. It can be stopped at any time: finished documents are kept, and the next sync goes on from there.

Run `integraldb sync` again whenever documents change. Unchanged files cost nothing, and files that were touched but have identical bytes aren't processed again.

## How it works, and why

- **Price lists are rows, not one "product"**. A 40-row price list becomes 40 `line_items`, each with SKU, price, currency, unit, minimum order quantity and page. The model's reply is constrained to a JSON schema and validated. If a page is too long for the model's context, or its reply is cut off, the page is split and retried rather than losing rows. If one page still fails, the rest of the document is indexed and `status` names the page (`sync --retry-failed` tries it again).
- **Extracted prices are checked against the page**. A row is kept only if its price is printed on the page it is cited to; a part number or minimum quantity that isn't printed there is removed. `status` reports how many rows were left out. This catches invented and misread prices, but not a real price attached to the wrong row, so open the cited page before ordering.
- **Price questions are answered from SQL**. "Cheapest M8 x 30 hex bolt" first finds the rows that match *all* of "m8 x 30 hex bolt" (not every bolt), and filters by supplier if you name one. `M8x30` and `M8 x 30`, or `KX220` and `KX-220`, are the same thing. If no row has the size or part number you asked for, it says so instead of offering another size. It sorts by price only when asked, and only within one currency and pricing unit. EUR 0.14 is never called "cheaper" than INR 11.20; the answer says the prices can't be compared directly. The UI shows the same rows as a table.
- **Text search is hybrid**. Vector similarity finds meaning ("does it need a braking resistor?"). SQLite FTS5 keyword ranking finds exact part numbers ("KX-230"), which embeddings handle poorly. The two rankings are fused by reciprocal rank fusion. A relevance floor means an unrelated question returns "not found" without calling the model at all, rather than a guess built on the nearest junk.
- **Answers are checked**. Every piece of evidence is numbered [S1…Sn]. An answer is flagged in the CLI and UI if it cites a number that wasn't given, cites nothing, or states a figure that isn't in the sources it cites. The words of an answer are not checked, only its citations and numbers.
- **Nothing is cut silently**. By default Ollama drops the start of a prompt that is too long. Here prompts are sized to the context first, Ollama is told not to truncate, and a reply that is incomplete counts as a failure.
- **Embedding models are never mixed**. Sync and questions both refuse an index that was built with another embedding model and tell you to run `integraldb reindex`, which clears the index so that the next sync rebuilds it.
- **Suppliers are deduplicated**: "Acme Fasteners Pvt. Ltd." and "ACME FASTENERS PRIVATE LIMITED" are one supplier.
- **Sync is a real sync**:
  - new and changed files are (re)processed in one transaction each
  - files deleted from the source are removed from answers, unless the source suddenly lists nothing at all (an unmounted drive, a folder no longer shared): that needs `--allow-empty`
  - a failed update keeps the previous good version and says so
  - failures store the real error, not a wrapper, and are retried at most 3 times per version (`--retry-failed` to force)
  - if Ollama is not running or a model is missing, the sync stops and says so, without using up those retries
- **Scanned PDFs are flagged** as "needs OCR" instead of being silently indexed as empty. In a document where only some pages are scanned, the rest is indexed and `status` lists how many pages have no text. There is no OCR built in.
- **Large catalogues are handled**: text is read with pypdf. On a real 89 MB, 382-page supplier catalogue, pdfplumber (used by v1) passed 3 GB of memory and had to be killed; pypdf read it in under a minute at about 320 MB.

## Eval

```powershell
.venv\Scripts\integraldb eval                       # offline, fake provider: tests retrieval and citations
.venv\Scripts\integraldb eval -p ollama             # real extraction and answers with your local models
```

The eval has 10 questions over the synthetic documents, each with the expected facts and the document they must be cited from:
- an exact price
- the cheapest of two suppliers
- a size and a part number spelled differently from the document
- a minimum order quantity
- a row on page 2 of a price list
- specs
- a note in running text
- a question the documents can't answer

It scores retrieval, answer and citation separately. The offline run passes 10/10. **It has not been run with a real model yet**, so no quality number is claimed. The similarity floors are estimates, not measurements on supplier documents: tune `INTEGRALDB_MIN_SIMILARITY` if good questions return "not found".

## Tests

```powershell
.venv\Scripts\python -m pytest -q                   # 123 tests, about 25 s, no network and no model
```

They cover:
- supplier dedupe and page-bounded chunking
- the full folder sync: multi-page price list, scanned PDF, unchanged files making no API calls, changed files replacing old rows, deleted files removing rows and search entries
- bounded retries with the real error kept, and a failed update keeping the previous version
- refusing to mix embedding models, and an unreadable PDF not stopping the sync
- matching the exact item, supplier filtering, and finding part numbers by keyword
- "not found" without a model call, and flagging invented or missing citations and wrong numbers
- checking extracted prices, part numbers and suppliers against the page, and splitting pages that are too long
- the Ollama adapter against a mocked server: requests, context limits, incomplete and invalid replies, error messages, refusing cloud models
- the command line and the web app
- a scan for API keys in tracked files

## Privacy

- Documents, the database and downloaded copies stay in `data/` (gitignored). Text for extraction, search and answers goes only to the Ollama server in `OLLAMA_HOST`, which is this machine by default.
- Ollama also offers cloud models, which run on ollama.com. They are refused before any document text is sent, also when a local name hides one, unless you set `INTEGRALDB_ALLOW_CLOUD=true`. To switch them off in Ollama itself, set `OLLAMA_NO_CLOUD=1` for the Ollama server.
- The web app binds to 127.0.0.1 and has no login: don't expose it to a network as it is.
- Use the synthetic demo documents for anything public, never real supplier files.

## History

- **v1** (on `main`) used Gemini and a hosted Supabase project, which no longer exists.
- **A later OpenAI rewrite** (never committed) downloaded 85 PDFs, but none were processed: its extraction call passed a parameter the installed OpenAI SDK doesn't accept.
- **v2** is a rewrite of both, and runs on local models through Ollama.

MIT licence.
