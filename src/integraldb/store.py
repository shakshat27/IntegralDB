"""Everything lives in one SQLite file: documents, suppliers, products, price-list line items,
text chunks with embeddings, and full-text indexes. No hosted database to lose."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .suppliers import supplier_key
from .text import match_keys

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY,
  source TEXT NOT NULL,            -- "folder:<path>" or "drive"
  source_id TEXT NOT NULL,         -- path relative to the folder, or Drive file id
  name TEXT NOT NULL,
  folder TEXT NOT NULL DEFAULT '', -- e.g. pricing / specs
  modified TEXT,                   -- remote modification stamp, to detect changes
  sha256 TEXT,
  local_path TEXT,
  status TEXT NOT NULL DEFAULT 'pending',   -- pending | ok | needs_ocr | error
  error TEXT,
  failed_modified TEXT,            -- remote stamp of the version that failed (retry only if it changes)
  attempts INTEGER NOT NULL DEFAULT 0,
  pages INTEGER,
  ingested_at TEXT,
  note TEXT,                       -- what a person should know about a document that was indexed
  UNIQUE (source, source_id)
);
CREATE TABLE IF NOT EXISTS suppliers (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, key TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS products (
  id INTEGER PRIMARY KEY,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  supplier_id INTEGER REFERENCES suppliers(id),
  name TEXT NOT NULL, category TEXT, specs TEXT NOT NULL DEFAULT '[]', highlights TEXT NOT NULL DEFAULT '[]',
  page INTEGER
);
CREATE TABLE IF NOT EXISTS line_items (
  id INTEGER PRIMARY KEY,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  supplier_id INTEGER REFERENCES suppliers(id),
  sku TEXT, description TEXT NOT NULL, price REAL, currency TEXT, unit TEXT, min_qty REAL, page INTEGER
);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page INTEGER NOT NULL, ord INTEGER NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(document_id);
CREATE INDEX IF NOT EXISTS items_doc ON line_items(document_id);
CREATE INDEX IF NOT EXISTS products_doc ON products(document_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, content='chunks', content_rowid='id', tokenize="unicode61 remove_diacritics 2 tokenchars '-_'");
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;

CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
  sku, description, content='line_items', content_rowid='id',
  tokenize="unicode61 remove_diacritics 2 tokenchars '-_'");
CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON line_items BEGIN
  INSERT INTO items_fts(rowid, sku, description) VALUES (new.id, coalesce(new.sku, ''), new.description); END;
CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON line_items BEGIN
  INSERT INTO items_fts(items_fts, rowid, sku, description)
  VALUES ('delete', old.id, coalesce(old.sku, ''), old.description); END;
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class EmbeddingMismatch(RuntimeError):
    pass


def attention(doc: dict) -> str | None:
    """What the user should know or do about a document, if anything."""
    if doc["status"] == "needs_ocr":
        return doc["error"] or "no text layer (scanned); OCR it first to make it searchable"
    if doc["status"] == "pending":
        return doc["error"] or "not processed yet; run sync again"
    return "; ".join(filter(None, (doc["error"], doc["note"]))) or None


@dataclass
class DocContent:
    """What one document contributes; replaced as a whole when the document changes."""
    supplier: str | None
    products: list[dict[str, Any]] = field(default_factory=list)
    line_items: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[tuple[int, str]] = field(default_factory=list)   # (page, text)
    embeddings: np.ndarray | None = None


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if "note" not in {r["name"] for r in self.db.execute("PRAGMA table_info(documents)")}:
            self.db.execute("ALTER TABLE documents ADD COLUMN note TEXT")      # database from an earlier version
        self.lock = threading.RLock()
        self._matrix: tuple[tuple, np.ndarray, np.ndarray] | None = None   # (cache key, ids, vectors)
        self.version = 0

    def close(self) -> None:
        self.db.close()

    # ---------------- meta / embedding model guard ----------------

    def get_meta(self, k: str) -> str | None:
        row = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def check_embedding_model(self, model_id: str) -> None:
        """Vectors from different embedding models can't be compared: refuse to mix them."""
        have = self.get_meta("embedding_model")
        # recorded together with the first vectors (replace_content), so a sync that fails pins nothing
        if have and have != model_id and self.db.execute("SELECT 1 FROM chunks LIMIT 1").fetchone():
            raise EmbeddingMismatch(
                f"this database was built with embeddings from {have!r}, but the provider uses {model_id!r}. "
                "Set the same provider and embedding model again, or run `integraldb reindex` and then `integraldb sync`.")

    # ---------------- documents ----------------

    def get_document(self, source: str, source_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM documents WHERE source=? AND source_id=?", (source, source_id)).fetchone()
        return dict(row) if row else None

    def documents(self, source: str | None = None) -> list[dict]:
        if source is None:
            rows = self.db.execute("SELECT * FROM documents ORDER BY folder, name").fetchall()
        else:
            rows = self.db.execute("SELECT * FROM documents WHERE source=? ORDER BY folder, name", (source,)).fetchall()
        return [dict(r) for r in rows]

    def upsert_document(self, source: str, source_id: str, **fields: Any) -> int:
        with self.lock, self.db:
            doc = self.get_document(source, source_id)
            if doc is None:
                cols = ["source", "source_id", *fields]
                cur = self.db.execute(
                    f"INSERT INTO documents({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    (source, source_id, *fields.values()))
                return int(cur.lastrowid)
            if fields:
                sets = ",".join(f"{k}=?" for k in fields)
                self.db.execute(f"UPDATE documents SET {sets} WHERE id=?", (*fields.values(), doc["id"]))
            return int(doc["id"])

    def delete_document(self, doc_id: int) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            self.version += 1

    def replace_content(self, doc_id: int, content: DocContent, embedding_id: str, **doc_fields: Any) -> None:
        """Swap a document's products, line items and chunks in one transaction: a failure leaves the
        previous version intact instead of a half-written one."""
        emb = content.embeddings
        if content.chunks and (emb is None or len(emb) != len(content.chunks)):
            raise ValueError("one embedding per chunk is required")
        with self.lock, self.db:
            supplier_id = self._supplier_id(content.supplier) if content.supplier else None
            for table in ("products", "line_items", "chunks"):
                self.db.execute(f"DELETE FROM {table} WHERE document_id=?", (doc_id,))
            if content.chunks:
                self.check_embedding_model(embedding_id)      # before the new vectors go in
            for p in content.products:
                self.db.execute(
                    "INSERT INTO products(document_id,supplier_id,name,category,specs,highlights,page) VALUES (?,?,?,?,?,?,?)",
                    (doc_id, supplier_id, p["name"], p.get("category"), json.dumps(p.get("specs", [])),
                     json.dumps(p.get("highlights", [])), p.get("page")))
            for it in content.line_items:
                self.db.execute(
                    "INSERT INTO line_items(document_id,supplier_id,sku,description,price,currency,unit,min_qty,page) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (doc_id, supplier_id, it.get("sku"), it["description"], it.get("price"), it.get("currency"),
                     it.get("unit"), it.get("min_qty"), it.get("page")))
            for i, (page, text) in enumerate(content.chunks):
                vec = np.asarray(emb[i], dtype=np.float32)
                self.db.execute("INSERT INTO chunks(document_id,page,ord,text,embedding) VALUES (?,?,?,?,?)",
                                (doc_id, page, i, text, vec.tobytes()))
            if content.chunks:
                size = self.db.execute("SELECT min(length(embedding)), max(length(embedding)) FROM chunks").fetchone()
                if size[0] != size[1]:
                    raise EmbeddingMismatch(f"{embedding_id!r} now returns {size[1] // 4} or {size[0] // 4} dimensions: "
                                            "the model changed under the same name. Run `integraldb reindex`.")
                self.db.execute("INSERT INTO meta(k,v) VALUES ('embedding_model',?) "
                                "ON CONFLICT(k) DO UPDATE SET v=excluded.v", (embedding_id,))
            if doc_fields:
                sets = ",".join(f"{k}=?" for k in doc_fields)
                self.db.execute(f"UPDATE documents SET {sets} WHERE id=?", (*doc_fields.values(), doc_id))
            self.version += 1

    def _supplier_id(self, name: str) -> int:
        key = supplier_key(name)
        row = self.db.execute("SELECT id, name FROM suppliers WHERE key=?", (key,)).fetchone()
        if row:
            if row["name"].isupper() and not name.strip().isupper():   # prefer "Acme Ltd" over "ACME LTD"
                self.db.execute("UPDATE suppliers SET name=? WHERE id=?", (name.strip(), row["id"]))
            return int(row["id"])
        return int(self.db.execute("INSERT INTO suppliers(name,key) VALUES (?,?)", (name.strip(), key)).lastrowid)

    def prune_suppliers(self) -> None:
        with self.lock, self.db:
            self.db.execute("""DELETE FROM suppliers WHERE id NOT IN (SELECT supplier_id FROM products WHERE supplier_id IS NOT NULL)
                               AND id NOT IN (SELECT supplier_id FROM line_items WHERE supplier_id IS NOT NULL)""")

    # ---------------- reading ----------------

    def suppliers(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM suppliers ORDER BY name")]

    def vectors(self) -> tuple[np.ndarray, np.ndarray]:
        """All chunk embeddings as one matrix (cached until the content changes)."""
        # data_version changes when another connection (e.g. a CLI sync while the UI runs) commits
        key = (self.version, self.db.execute("PRAGMA data_version").fetchone()[0])
        if self._matrix and self._matrix[0] == key:
            return self._matrix[1], self._matrix[2]
        rows = self.db.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1), np.float32)
        self._matrix = (key, ids, mat)
        return ids, mat

    def chunk_rows(self, ids: Iterable[int]) -> dict[int, dict]:
        ids = list(ids)
        if not ids:
            return {}
        q = f"""SELECT c.id, c.page, c.text, d.name AS file, d.folder, d.id AS document_id,
                  (SELECT s.name FROM suppliers s WHERE s.id = coalesce(
                     (SELECT supplier_id FROM line_items WHERE document_id=d.id LIMIT 1),
                     (SELECT supplier_id FROM products WHERE document_id=d.id LIMIT 1))) AS supplier
                FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id IN ({','.join('?' * len(ids))})"""
        return {r["id"]: dict(r) for r in self.db.execute(q, ids)}

    def fts(self, table: str, match: str, limit: int) -> list[tuple[int, float]]:
        if table not in ("chunks_fts", "items_fts"):
            raise ValueError(table)
        rows = self.db.execute(f"SELECT rowid, bm25({table}) FROM {table} WHERE {table} MATCH ? ORDER BY 2 LIMIT ?",
                               (match, limit)).fetchall()
        return [(int(r[0]), float(r[1])) for r in rows]

    def item_rows(self, match: str | None = None) -> list[dict]:
        """Price rows matching an FTS query, or all of them. Not limited: the cheapest may be any of them."""
        q = f"""SELECT i.*, s.name AS supplier, s.key AS supplier_key, d.name AS file, d.folder
                FROM line_items i JOIN documents d ON d.id=i.document_id LEFT JOIN suppliers s ON s.id=i.supplier_id
                {"WHERE i.id IN (SELECT rowid FROM items_fts WHERE items_fts MATCH ?)" if match else ""} ORDER BY i.id"""
        return [dict(r) for r in self.db.execute(q, (match,) if match else ())]

    def item_vocabulary(self) -> set[str]:
        words: set[str] = set()
        for (d,) in self.db.execute("SELECT description FROM line_items"):
            words |= match_keys(d)
        return words

    def products_for(self, doc_ids: Iterable[int]) -> list[dict]:
        doc_ids = list(doc_ids)
        if not doc_ids:
            return []
        q = f"""SELECT p.*, s.name AS supplier, d.name AS file FROM products p JOIN documents d ON d.id=p.document_id
                LEFT JOIN suppliers s ON s.id=p.supplier_id WHERE p.document_id IN ({','.join('?' * len(doc_ids))})"""
        out = []
        for r in self.db.execute(q, doc_ids):
            d = dict(r)
            d["specs"], d["highlights"] = json.loads(d["specs"]), json.loads(d["highlights"])
            out.append(d)
        return out

    def clear(self) -> None:
        """Forget everything that was indexed; the next sync rebuilds it."""
        with self.lock, self.db:
            for table in ("documents", "suppliers", "meta"):
                self.db.execute(f"DELETE FROM {table}")
            self.version += 1

    def stats(self) -> dict[str, Any]:
        by_status = {r[0]: r[1] for r in self.db.execute("SELECT status, count(*) FROM documents GROUP BY status")}
        count = lambda t: self.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]  # noqa: E731
        return {"documents": by_status, "suppliers": count("suppliers"), "products": count("products"),
                "line_items": count("line_items"), "chunks": count("chunks"),
                "embedding_model": self.get_meta("embedding_model")}
