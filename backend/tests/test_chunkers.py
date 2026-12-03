import pytest

from app.ingestion.chunkers import chunk_text

TEXT = ("Alpha beta gamma. Delta epsilon zeta! Eta theta iota?\n\n"
        "Kappa lambda mu nu. Xi omicron pi rho sigma. Tau upsilon phi chi psi omega.\n\n" * 6)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
@pytest.mark.parametrize("size,overlap", [(100, 20), (200, 0), (400, 50)])
def test_offsets_and_size(strategy, size, overlap):
    chunks = chunk_text(TEXT, strategy, size, overlap)
    assert chunks
    for c in chunks:
        assert TEXT[c.start:c.end] == c.text          # offsets are exact
        assert c.text == c.text.strip()
        assert len(c.text) <= size                     # no oversize chunks


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_full_coverage(strategy):
    chunks = chunk_text(TEXT, strategy, 150, 30)
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    missing = [i for i, ch in enumerate(TEXT) if not ch.isspace() and i not in covered]
    assert not missing


def test_recursive_respects_paragraphs():
    text = "First paragraph here.\n\nSecond paragraph here."
    assert [c.text for c in chunk_text(text, "recursive", 30, 0)] == ["First paragraph here.", "Second paragraph here."]


def test_long_sentence_falls_back_to_hard_cut():
    chunks = chunk_text("x" * 1000, "sentence", 300, 0)
    assert len(chunks) >= 4 and all(len(c.text) <= 300 for c in chunks)


def test_bad_args():
    with pytest.raises(ValueError):
        chunk_text("abc", "fixed", 10, 10)
    with pytest.raises(ValueError):
        chunk_text("abc", "nope")
