import logging
import threading

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, FilterSelector, MatchAny, MatchValue, PointStruct, VectorParams,
)

from app.core.config import get_settings

log = logging.getLogger(__name__)
_client: QdrantClient | None = None
_lock = threading.Lock()


def client() -> QdrantClient:
    """Embedded (on-disk) Qdrant by default; a server if QDRANT_URL is set."""
    global _client
    with _lock:
        if _client is None:
            s = get_settings()
            _client = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=str(s.qdrant_path))
        return _client


def ensure_collection(name: str, dim: int) -> None:
    c = client()
    if not c.collection_exists(name):
        c.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        log.info("Created collection %s (dim=%d)", name, dim)


def upsert(name: str, ids: list[str], vectors, payloads: list[dict]) -> None:
    points = [PointStruct(id=i, vector=v.tolist(), payload=p) for i, v, p in zip(ids, vectors, payloads)]
    for i in range(0, len(points), 256):
        client().upsert(name, points=points[i : i + 256])


def search(name: str, vector, limit: int, doc_ids: list[str] | None) -> list[tuple[str, float]]:
    c = client()
    if not c.collection_exists(name):
        return []
    flt = Filter(must=[FieldCondition(key="doc_id", match=MatchAny(any=doc_ids))]) if doc_ids else None
    res = c.query_points(name, query=vector.tolist(), limit=limit, query_filter=flt, with_payload=False)
    return [(str(p.id), float(p.score)) for p in res.points]


def delete_doc(doc_id: str) -> None:
    c = client()
    flt = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
    for col in c.get_collections().collections:
        c.delete(col.name, points_selector=FilterSelector(filter=flt))
