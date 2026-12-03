"""Pure metric functions (no I/O) so they are trivially unit-testable.

Relevance is defined by *evidence span overlap*, not chunk IDs, so the same labelled dataset
stays valid for every chunking strategy."""
import math
from dataclasses import dataclass

KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class Span:
    doc_id: str
    page: int
    start: int
    end: int


def chunk_matches(chunk: dict, span: Span, min_overlap: float = 0.5) -> bool:
    """Chunk is relevant to an evidence span if it covers >= min_overlap of the evidence characters."""
    if chunk["doc_id"] != span.doc_id or chunk["page"] != span.page:
        return False
    overlap = min(chunk["char_end"], span.end) - max(chunk["char_start"], span.start)
    return overlap / max(1, span.end - span.start) >= min_overlap


def question_metrics(ranked: list[dict], spans: list[Span], ks=KS) -> dict:
    """ranked: retrieved chunks best-first. spans: gold evidence (>=1) for one answerable question."""
    rel = [[chunk_matches(c, s) for s in spans] for c in ranked]  # rel[rank][evidence]
    out: dict[str, float] = {}
    for k in ks:
        top = rel[:k]
        covered = sum(any(row[j] for row in top) for j in range(len(spans)))
        out[f"recall@{k}"] = covered / len(spans)
        out[f"precision@{k}"] = sum(any(row) for row in top) / k
        out[f"hit@{k}"] = 1.0 if any(any(row) for row in top) else 0.0
    first = next((i for i, row in enumerate(rel, 1) if any(row)), None)
    out["rr"] = 1.0 / first if first else 0.0
    return out


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]


def aggregate(per_question: list[dict]) -> dict:
    keys = per_question[0].keys() if per_question else []
    agg = {k: round(mean([q[k] for q in per_question]), 4) for k in keys}
    if "rr" in agg:
        agg["mrr"] = agg.pop("rr")
    return agg
