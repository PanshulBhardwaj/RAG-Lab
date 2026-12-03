import pytest

from app.evaluation.metrics import Span, aggregate, chunk_matches, percentile, question_metrics
from app.retrieval.fusion import rrf


def ch(start, end, doc="d", page=1):
    return {"doc_id": doc, "page": page, "char_start": start, "char_end": end}


GOLD = [Span("d", 1, 100, 200)]


def test_chunk_matches():
    assert chunk_matches(ch(50, 250), GOLD[0])
    assert chunk_matches(ch(150, 400), GOLD[0])          # exactly 50% of evidence
    assert not chunk_matches(ch(160, 400), GOLD[0])      # 40%
    assert not chunk_matches(ch(0, 300, doc="x"), GOLD[0])
    assert not chunk_matches(ch(0, 300, page=2), GOLD[0])


def test_ranked_metrics():
    ranked = [ch(0, 50), ch(300, 400), ch(90, 210), ch(500, 600)]  # first relevant at rank 3
    m = question_metrics(ranked, GOLD, ks=(1, 3, 5))
    assert m["rr"] == pytest.approx(1 / 3)
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["hit@5"] == 1
    assert m["recall@1"] == 0 and m["recall@3"] == 1
    assert m["precision@3"] == pytest.approx(1 / 3)
    assert m["precision@5"] == pytest.approx(1 / 5)


def test_miss_and_multi_evidence():
    spans = [Span("d", 1, 0, 10), Span("d", 1, 100, 110)]
    m = question_metrics([ch(0, 20)], spans, ks=(1, 5))
    assert m["recall@5"] == 0.5 and m["rr"] == 1.0
    assert question_metrics([ch(900, 950)], spans, ks=(5,))["rr"] == 0.0


def test_aggregate_and_percentile():
    agg = aggregate([{"rr": 1.0, "hit@5": 1.0}, {"rr": 0.0, "hit@5": 1.0}])
    assert agg["mrr"] == 0.5 and agg["hit@5"] == 1.0
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 10
    assert percentile([], 50) == 0.0


def test_rrf():
    fused = dict(rrf([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] < fused["a"] and "d" in fused
    assert [x for x, _ in rrf([["a"], ["b"], ["b"]])][0] == "b"
