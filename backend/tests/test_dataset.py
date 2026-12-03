from pathlib import Path

from app.evaluation.dataset import load_dataset, locate

EVAL = Path(__file__).resolve().parents[1] / "eval_data"


def test_locate_is_whitespace_tolerant():
    assert locate("a  quick\nbrown   fox", "quick brown fox") == (3, 20)
    assert locate("nothing here", "missing") is None


def test_every_evidence_span_exists_in_its_document():
    qs = load_dataset(EVAL / "questions.jsonl")
    assert any(q.answerable for q in qs) and any(not q.answerable for q in qs)
    for q in qs:
        if q.answerable:
            text = (EVAL / "docs" / q.doc).read_text(encoding="utf-8")
            for ev in q.evidence:
                assert locate(text, ev["text"]), f"{q.id}: evidence not found"
