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

The demo uses an offline **fake provider**. It parses the synthetic documents with regular expressions and restates the top sources, so the app runs with no API key. It proves the plumbing, not the intelligence: real extraction and answers need OpenAI.

## Real use

```powershell
$env:OPENAI_API_KEY = "<key>"                       # or put it in .env (gitignored)
.venv\Scripts\integraldb sync --folder "D:\supplier-docs"
# or Google Drive, via a service account that has read access to the folders:
$env:GOOGLE_SERVICE_ACCOUNT_FILE = "C:\keys\integraldb-sa.json"
$env:INTEGRALDB_DRIVE_FOLDERS = "pricing=<folder id>,specs=<folder id>"
.venv\Scripts\integraldb sync --drive
.venv\Scripts\integraldb status                     # what's indexed, what failed and why, what needs OCR
.venv\Scripts\integraldb ui
```

| Setting | Default | |
|---|---|---|
| `INTEGRALDB_DATA_DIR` | `data` | the SQLite file and downloaded copies |
| `INTEGRALDB_PROVIDER` | `openai` | `openai` or `fake` |
| `INTEGRALDB_GENERATION_MODEL` | `gpt-5-mini` | extraction and answers |
| `INTEGRALDB_EMBEDDING_MODEL` | `text-embedding-3-small` | changing it requires `integraldb reindex` (the database refuses to mix embedding models) |

Run `integraldb sync` again whenever documents change. Unchanged files cost nothing, and files that changed but have identical bytes aren't re-sent to the API.

## How it works, and why

- **Price lists are rows, not one "product"**. A 40-row price list becomes 40 `line_items`, each with SKU, price, currency, unit, minimum order quantity and page. Long documents are extracted in page batches, so nothing is cut off at a prompt limit. Extraction uses OpenAI **structured outputs**, so the model's reply is validated against the schema rather than parsed from free text.
- **Price questions are answered from SQL**. "Cheapest M8 x 30 hex bolt" first finds the rows that match *all* of "m8 x 30 hex bolt" (not every bolt), and filters by supplier if you name one. It sorts by price only when asked, and only within one currency and pricing unit. EUR 0.14 is never called "cheaper" than INR 11.20; the answer says the prices can't be compared directly. The model receives those exact rows, and the UI shows them as a table straight from the database, so the numbers can be checked without trusting the model.
- **Text search is hybrid**. Vector similarity finds meaning ("does it need a braking resistor?"). SQLite FTS5 keyword ranking finds exact part numbers ("KX-230"), which embeddings handle poorly. The two rankings are fused by reciprocal rank fusion. A relevance floor means an unrelated question returns "not found" without calling the model at all, rather than a guess built on the nearest junk.
- **Citations are checked**. Every piece of evidence is numbered [S1…Sn]. An answer that cites a number that wasn't given, or cites nothing, is flagged as ungrounded in the CLI and UI.
- **Suppliers are deduplicated**: "Acme Fasteners Pvt. Ltd." and "ACME FASTENERS PRIVATE LIMITED" are one supplier.
- **Sync is a real sync**:
  - new and changed files are (re)processed in one transaction each
  - files deleted from the source are removed from answers
  - a failed update keeps the previous good version and says so
  - failures store the real error, not a wrapper, and are retried at most 3 times per version (`--retry-failed` to force)
- **Scanned PDFs are flagged** as "needs OCR" instead of being silently indexed as empty. There is no OCR built in.
- **Large catalogues are handled**: text is read with pypdf. On a real 89 MB, 382-page supplier catalogue, pdfplumber (used by v1) passed 3 GB of memory and had to be killed; pypdf read it in under a minute at about 320 MB.

## Eval

```powershell
.venv\Scripts\integraldb eval                       # offline, fake provider: tests retrieval and citations
.venv\Scripts\integraldb eval -p openai             # real extraction and answers (costs a few cents)
```

The eval has 8 questions over the synthetic documents, each with the expected facts and the document they must be cited from:
- an exact price
- the cheapest of two suppliers
- a minimum order quantity
- a row on page 2 of a price list
- specs
- a note in running text
- a question the documents can't answer

It scores retrieval, answer and citation separately. The offline run passes 8/8. **The OpenAI run has not been done yet**, so no quality number is claimed.

## Tests

```powershell
.venv\Scripts\python -m pytest -q                   # 24 tests, ~6 s, no network
```

They cover:
- supplier dedupe and page-bounded chunking
- the full folder sync: multi-page price list, scanned PDF, unchanged files making no API calls, changed files replacing old rows, deleted files removing rows and search entries
- bounded retries with the real error kept, and a failed update keeping the previous version
- refusing to mix embedding models, and an unreadable PDF not stopping the sync
- matching the exact item, supplier filtering, and finding part numbers by keyword
- "not found" without a model call, and flagging invented or missing citations
- the OpenAI adapter (structured outputs, batched embeddings, errors), using a stub client
- a scan for API keys in tracked files

## Privacy

- Documents, the database and downloaded copies stay in `data/` (gitignored). Only text sent for extraction, embedding and answers goes to OpenAI.
- The web app binds to 127.0.0.1 and has no login: don't expose it to a network as it is.
- Use the synthetic demo documents for anything public, never real supplier files.

## History

- **v1** (on `main`) used Gemini and a hosted Supabase project, which no longer exists.
- **A later OpenAI rewrite** (never committed) downloaded 85 PDFs, but none were processed: its extraction call passed a parameter the installed OpenAI SDK doesn't accept.
- **v2** is a rewrite of both.

MIT licence.
