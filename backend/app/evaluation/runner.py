import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app import db, indexing
from app.core.config import get_settings
from app.core.errors import DuplicateDocument
from app.evaluation import metrics as M
from app.evaluation.dataset import load_dataset, locate
from app.ingestion.loaders import load_pages
from app.retrieval.pipeline import retrieve
from app.schemas import RetrievalConfig

log = logging.getLogger(__name__)
EVAL_K = 10  # always retrieve 10 so Recall/Precision@{1,3,5,10} come from the same run


def ensure_eval_docs() -> dict[str, str]:
    """Ingest eval_data/docs/* as source='eval' (hidden from the user library). Returns filename -> doc_id."""
    mapping: dict[str, str] = {}
    for p in sorted((get_settings().eval_dir / "docs").glob("*")):
        if p.suffix.lower() not in indexing.ALLOWED_EXT:
            continue
        try:
            mapping[p.name] = indexing.ingest_bytes(p.name, p.read_bytes(), source="eval")["id"]
        except DuplicateDocument as d:
            mapping[p.name] = d.doc_id
    return mapping


def resolve_spans(questions, doc_map: dict[str, str]) -> dict[str, list[M.Span]]:
    pages_cache: dict[str, dict[int, str]] = {}
    out: dict[str, list[M.Span]] = {}
    for q in questions:
        if not q.answerable:
            continue
        doc_id = doc_map[q.doc]
        if doc_id not in pages_cache:
            pages_cache[doc_id] = {p.number: p.text for p in load_pages(Path(indexing.get_document(doc_id)["path"]))}
        spans = []
        for ev in q.evidence:
            loc = locate(pages_cache[doc_id][ev["page"]], ev["text"])
            if loc is None:
                raise ValueError(f"[{q.id}] evidence not found in {q.doc} p.{ev['page']}: {ev['text'][:60]}")
            spans.append(M.Span(doc_id, ev["page"], *loc))
        out[q.id] = spans
    return out


def run_config(cfg: RetrievalConfig, name: str | None = None, dataset_path: Path | None = None) -> dict:
    path = dataset_path or get_settings().eval_dir / "questions.jsonl"
    questions = load_dataset(path)
    doc_map = ensure_eval_docs()
    doc_ids = list(doc_map.values())
    spans = resolve_spans(questions, doc_map)
    indexing.ensure_index(cfg, doc_ids)
    rcfg = cfg.model_copy(update={"top_k": EVAL_K, "candidates": max(cfg.candidates, EVAL_K)})
    retrieve(questions[0].question, rcfg, doc_ids)  # warm-up: model loading must not pollute latency

    per_q, details, totals = [], [], []
    stage: dict[str, list[float]] = {}
    answerable_rejected, unanswerable_rejected = [], []
    for q in questions:
        res = retrieve(q.question, rcfg, doc_ids)
        totals.append(res.timings_ms.get("total", 0.0))
        for k, v in res.timings_ms.items():
            stage.setdefault(k, []).append(v)
        d = {"id": q.id, "question": q.question, "answerable": q.answerable,
             "gate_score": res.gate_score, "passes_gate": res.passes_gate, "latency_ms": res.timings_ms.get("total")}
        if q.answerable:
            m = M.question_metrics([c.model_dump() for c in res.chunks], spans[q.id])
            per_q.append(m)
            answerable_rejected.append(0.0 if res.passes_gate else 1.0)
            d.update(hit5=m["hit@5"], rr=m["rr"], top_chunk=res.chunks[0].text[:160] if res.chunks else None)
        else:
            unanswerable_rejected.append(0.0 if res.passes_gate else 1.0)
        details.append(d)

    metrics = M.aggregate(per_q)
    metrics.update(
        n_answerable=len(per_q), n_unanswerable=len(unanswerable_rejected),
        latency_p50_ms=round(M.percentile(totals, 50), 2), latency_p95_ms=round(M.percentile(totals, 95), 2),
        latency_mean_by_stage_ms={k: round(M.mean(v), 2) for k, v in stage.items()},
        rejection_accuracy=round(M.mean(unanswerable_rejected), 4),
        false_rejection_rate=round(M.mean(answerable_rejected), 4),
    )
    name = name or "custom"
    with db.connect() as conn:
        cur = conn.execute(
            "INSERT INTO eval_runs(name, created_at, config_json, metrics_json, details_json) VALUES (?,?,?,?,?)",
            (name, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             cfg.model_dump_json(), json.dumps(metrics), json.dumps(details)),
        )
        run_id = cur.lastrowid
    log.info("Eval %s: hit@5=%.3f mrr=%.3f", name, metrics["hit@5"], metrics["mrr"])
    return {"id": run_id, "name": name, "config": cfg.model_dump(), "metrics": metrics}


def list_runs(with_details: bool = False) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute("SELECT * FROM eval_runs ORDER BY id DESC").fetchall()
    out = []
    for r in rows:
        item = {"id": r["id"], "name": r["name"], "created_at": r["created_at"],
                "config": json.loads(r["config_json"]), "metrics": json.loads(r["metrics_json"])}
        if with_details:
            item["details"] = json.loads(r["details_json"])
        out.append(item)
    return out
