import logging
import time

from app import indexing
from app.core.config import get_settings
from app.embeddings.embedder import get_embedder
from app.retrieval import bm25
from app.retrieval.fusion import rrf
from app.retrieval.reranker import get_reranker
from app.schemas import RetrievalConfig, RetrievalResult, RetrievedChunk
from app.vectorstore import qdrant_store as store

log = logging.getLogger(__name__)


def resolve_doc_ids(doc_ids: list[str] | None) -> list[str]:
    """No filter = all user uploads (eval corpus documents are excluded)."""
    if doc_ids:
        return doc_ids
    return [d["id"] for d in indexing.list_documents("upload")]


def retrieve(query: str, cfg: RetrievalConfig, doc_ids: list[str] | None = None) -> RetrievalResult:
    s = get_settings()
    doc_ids = resolve_doc_ids(doc_ids)
    if not doc_ids:
        return RetrievalResult(query=query, config=cfg, chunks=[], timings_ms={}, gate_score=None, passes_gate=False)
    indexing.ensure_index(cfg, doc_ids)  # lazy index build; excluded from latency numbers

    t: dict[str, float] = {}
    t0 = time.perf_counter()

    def lap(name: str, start: float) -> float:
        now = time.perf_counter()
        t[name] = round((now - start) * 1000, 2)
        return now

    mark = time.perf_counter()
    qvec = get_embedder(cfg.embedding_model).embed_query(query)
    mark = lap("embed", mark)

    dense = store.search(cfg.index_key, qvec, cfg.candidates, doc_ids)
    mark = lap("dense_search", mark)
    dense_rank = {cid: i for i, (cid, _) in enumerate(dense, 1)}
    dense_score = dict(dense)
    order = [cid for cid, _ in dense]
    rrf_score: dict[str, float] = {}
    bm25_rank: dict[str, int] = {}

    if cfg.hybrid:
        kw = bm25.search(cfg.index_key, query, cfg.candidates, doc_ids)
        mark = lap("bm25_search", mark)
        bm25_rank = {cid: i for i, (cid, _) in enumerate(kw, 1)}
        fused = rrf([[c for c, _ in dense], [c for c, _ in kw]])
        rrf_score = dict(fused)
        order = [c for c, _ in fused][: cfg.candidates]
        lap("fusion", mark)
        mark = time.perf_counter()

    rows = indexing.fetch_chunks(order)
    order = [c for c in order if c in rows]

    rerank_score: dict[str, float] = {}
    if cfg.rerank and order:
        scores = get_reranker(cfg.reranker_model).predict(query, [rows[c]["text"] for c in order])
        rerank_score = dict(zip(order, scores))
        order = sorted(order, key=lambda c: rerank_score[c], reverse=True)
        mark = lap("rerank", mark)

    def final_score(c: str) -> float:
        if cfg.rerank:
            return rerank_score[c]
        return rrf_score[c] if cfg.hybrid else dense_score[c]

    chunks = []
    for c in order[: cfg.top_k]:
        r = rows[c]
        chunks.append(RetrievedChunk(
            chunk_id=c, doc_id=r["doc_id"], filename=r["filename"], page=r["page"],
            chunk_index=r["chunk_index"], char_start=r["char_start"], char_end=r["char_end"], text=r["text"],
            score=final_score(c), dense_score=dense_score.get(c), dense_rank=dense_rank.get(c),
            bm25_rank=bm25_rank.get(c), rrf_score=rrf_score.get(c), rerank_score=rerank_score.get(c),
        ))
    t["total"] = round((time.perf_counter() - t0) * 1000, 2)

    # Relevance gate: decides whether the question is answerable from the corpus at all.
    if cfg.rerank and rerank_score:
        gate, passes = max(rerank_score.values()), max(rerank_score.values()) >= s.min_rerank_score
    elif dense:
        gate, passes = dense[0][1], dense[0][1] >= s.min_dense_score
    else:
        gate, passes = None, False
    return RetrievalResult(query=query, config=cfg, chunks=chunks, timings_ms=t, gate_score=gate, passes_gate=passes)
