import sqlite3
from contextlib import contextmanager

from app.core.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
  source TEXT NOT NULL DEFAULT 'upload', size_bytes INTEGER NOT NULL,
  n_pages INTEGER NOT NULL, path TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  index_key TEXT NOT NULL, page INTEGER NOT NULL, chunk_index INTEGER NOT NULL,
  char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_key ON chunks(index_key, doc_id);
CREATE TABLE IF NOT EXISTS index_status (
  doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  index_key TEXT NOT NULL, n_chunks INTEGER NOT NULL,
  PRIMARY KEY (doc_id, index_key)
);
CREATE TABLE IF NOT EXISTS eval_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, created_at TEXT NOT NULL,
  config_json TEXT NOT NULL, metrics_json TEXT NOT NULL, details_json TEXT NOT NULL
);
"""


@contextmanager
def connect():
    conn = sqlite3.connect(get_settings().db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
