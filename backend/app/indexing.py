"""Document lifecycle: validate -> dedupe -> store -> chunk -> embed -> index.
Indexes are keyed by RetrievalConfig.index_key and built lazily, so comparing chunkers or
embedding models never requires re-uploading documents."""
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app import db
from app.core.config import get_settings
from app.core.errors import DuplicateDocument, InvalidDocument
from app.embeddings.embedder import get_embedder
from app.ingestion.chunkers import chunk_text
from app.ingestion.loaders import load_pages
from app.retrieval import bm25
from app.schemas import RetrievalConfig
from app.vectorstore import qdrant_store as store

log = logging.getLogger(__name__)
ALLOWED_EXT = {".pdf", ".txt"}


def ingest_bytes(filename: str, data: bytes, source: str = "upload") -> dict:
    s = get_settings()
    name = Path(filename).name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise InvalidDocument(f"Unsupported file type '{ext}'. Use .pdf or .txt")
    if not data:
        raise InvalidDocument("File is empty")
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise InvalidDocument(f"File exceeds {s.max_upload_mb} MB limit")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise InvalidDocument("File is not a valid PDF")

    digest = hashlib.sha256(data).hexdigest()
    with db.connect() as conn:
        row = conn.execute("SELECT id, filename FROM documents WHERE sha256=?", (digest,)).fetchone()
    if row:
        raise DuplicateDocument(row["id"], row["filename"])

    doc_id = str(uuid.uuid4())
    path = s.uploads_dir / f"{doc_id}{ext}"
    path.write_bytes(data)
    try:
        pages = load_pages(path)  # validates parseability
        doc = {
            "id": doc_id, "filename": name, "sha256": digest, "source": source,
            "size_bytes": len(data), "n_pages": len(pages), "path": str(path),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO documents VALUES (:id,:filename,:sha256,:source,:size_bytes,:n_pages,:path,:created_at)", doc
            )
        index_document(doc, RetrievalConfig())
    except Exception:
        path.unlink(missing_ok=True)
        delete_document(doc_id)
        raise
    log.info("Ingested %s (%d pages)", name, len(pages))
    return doc


def index_document(doc: dict, cfg: RetrievalConfig) -> int:
    pages = load_pages(Path(doc["path"]))
    rows, texts = [], []
    for page in pages:
        for c in chunk_text(page.text, cfg.chunker, cfg.chunk_size, cfg.chunk_overlap):
            rows.append({
                "id": str(uuid.uuid4()), "doc_id": doc["id"], "index_key": cfg.index_key,
                "page": page.number, "chunk_index": len(rows),
                "char_start": c.start, "char_end": c.end, "text": c.text,
            })
            texts.append(c.text)
    if not rows:
        raise InvalidDocument("Document produced no chunks")
    embedder = get_embedder(cfg.embedding_model)
    vectors = embedder.embed_documents(texts)
    store.ensure_collection(cfg.index_key, vectors.shape[1])
    store.upsert(
        cfg.index_key, [r["id"] for r in rows], vectors,
        [{"doc_id": r["doc_id"], "page": r["page"]} for r in rows],
    )
    with db.connect() as conn:
        conn.executemany(
            "INSERT INTO chunks VALUES (:id,:doc_id,:index_key,:page,:chunk_index,:char_start,:char_end,:text)", rows
        )
        conn.execute("INSERT OR REPLACE INTO index_status VALUES (?,?,?)", (doc["id"], cfg.index_key, len(rows)))
    bm25.invalidate(cfg.index_key)
    log.info("Indexed %s under %s: %d chunks", doc["filename"], cfg.index_key, len(rows))
    return len(rows)


def ensure_index(cfg: RetrievalConfig, doc_ids: list[str]) -> None:
    """Index any of `doc_ids` not yet indexed under cfg (lazy, one-time cost per config)."""
    if not doc_ids:
        return
    q = ",".join("?" * len(doc_ids))
    with db.connect() as conn:
        done = {r[0] for r in conn.execute(
            f"SELECT doc_id FROM index_status WHERE index_key=? AND doc_id IN ({q})", [cfg.index_key, *doc_ids])}
        todo = [dict(r) for r in conn.execute(
            f"SELECT * FROM documents WHERE id IN ({q})", doc_ids) if r["id"] not in done]
    for doc in todo:
        index_document(doc, cfg)


def list_documents(source: str | None = "upload") -> list[dict]:
    with db.connect() as conn:
        if source:
            rows = conn.execute("SELECT * FROM documents WHERE source=? ORDER BY created_at DESC", (source,))
        else:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC")
        return [dict(r) for r in rows]


def get_document(doc_id: str) -> dict | None:
    with db.connect() as conn:
        r = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        return dict(r) if r else None


def delete_document(doc_id: str) -> bool:
    doc = get_document(doc_id)
    try:
        store.delete_doc(doc_id)
    except Exception as e:  # collection may not exist yet
        log.warning("Vector delete failed for %s: %s", doc_id, e)
    with db.connect() as conn:
        conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))  # cascades to chunks/index_status
    if doc:
        Path(doc["path"]).unlink(missing_ok=True)
    bm25.invalidate()
    return doc is not None


def fetch_chunks(chunk_ids: list[str]) -> dict[str, dict]:
    if not chunk_ids:
        return {}
    q = ",".join("?" * len(chunk_ids))
    with db.connect() as conn:
        rows = conn.execute(
            f"SELECT c.*, d.filename FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE c.id IN ({q})", chunk_ids)
        return {r["id"]: dict(r) for r in rows}
