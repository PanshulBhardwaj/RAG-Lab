import re
import threading

from app import db

_cache: dict[str, tuple[object, list[str], list[str]]] = {}
_lock = threading.Lock()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def invalidate(index_key: str | None = None) -> None:
    with _lock:
        if index_key is None:
            _cache.clear()
        else:
            _cache.pop(index_key, None)


def _get(index_key: str):
    with _lock:
        if index_key in _cache:
            return _cache[index_key]
    from rank_bm25 import BM25Okapi

    with db.connect() as conn:
        rows = conn.execute("SELECT id, doc_id, text FROM chunks WHERE index_key=?", (index_key,)).fetchall()
    if not rows:
        return None
    entry = (BM25Okapi([tokenize(r["text"]) for r in rows]), [r["id"] for r in rows], [r["doc_id"] for r in rows])
    with _lock:
        _cache[index_key] = entry
    return entry


def search(index_key: str, query: str, limit: int, doc_ids: list[str] | None) -> list[tuple[str, float]]:
    entry = _get(index_key)
    tokens = tokenize(query)
    if entry is None or not tokens:
        return []
    model, ids, docs = entry
    scores = model.get_scores(tokens)
    allowed = set(doc_ids) if doc_ids else None
    ranked = sorted(
        ((ids[i], float(s)) for i, s in enumerate(scores) if s > 0 and (allowed is None or docs[i] in allowed)),
        key=lambda x: x[1], reverse=True,
    )
    return ranked[:limit]
