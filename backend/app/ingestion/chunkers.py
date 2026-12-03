"""Chunking strategies. Every chunk keeps (start, end) offsets into the page text, so
evaluation can judge relevance by evidence-span overlap regardless of chunker."""
import re
from dataclasses import dataclass

Span = tuple[int, int]


@dataclass
class Chunk:
    text: str
    start: int
    end: int


def _trim(text: str, s: int, e: int) -> Span | None:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return (s, e) if e > s else None


def _split(text: str, lo: int, hi: int, pattern: str) -> list[Span]:
    spans, pos = [], lo
    for m in re.finditer(pattern, text[lo:hi]):
        t = _trim(text, pos, lo + m.start())
        if t:
            spans.append(t)
        pos = lo + m.end()
    t = _trim(text, pos, hi)
    if t:
        spans.append(t)
    return spans


_PARA = r"\n\s*\n"
_SENT = r"(?<=[.!?])\s+"


def _fixed_spans(text: str, lo: int, hi: int, size: int, overlap: int) -> list[Span]:
    spans, start, step = [], lo, max(1, size - overlap)
    while start < hi:
        end = min(start + size, hi)
        t = _trim(text, start, end)
        if t:
            spans.append(t)
        if end >= hi:
            break
        start += step
    return spans


def _expand(text: str, span: Span, size: int, overlap: int, levels: list[str]) -> list[Span]:
    """Split a span into units <= size, trying coarse separators first."""
    if span[1] - span[0] <= size:
        return [span]
    if not levels:
        return _fixed_spans(text, span[0], span[1], size, overlap)
    parts = _split(text, span[0], span[1], levels[0])
    if len(parts) <= 1:
        return _expand(text, span, size, overlap, levels[1:])
    out: list[Span] = []
    for p in parts:
        out.extend(_expand(text, p, size, overlap, levels[1:]))
    return out


def _pack(text: str, units: list[Span], size: int, overlap: int) -> list[Chunk]:
    """Greedily merge consecutive units up to `size`; carry trailing units as overlap."""
    groups: list[list[Span]] = []
    cur: list[Span] = []
    for u in units:
        if cur and u[1] - cur[0][0] > size:
            groups.append(cur)
            carry: list[Span] = []
            for prev in reversed(cur):
                if cur[-1][1] - prev[0] <= overlap:
                    carry.insert(0, prev)
                else:
                    break
            cur = carry
            while cur and u[1] - cur[0][0] > size:
                cur.pop(0)
        cur.append(u)
    if cur:
        groups.append(cur)
    return [Chunk(text[g[0][0]:g[-1][1]], g[0][0], g[-1][1]) for g in groups]


def chunk_text(text: str, strategy: str, size: int = 800, overlap: int = 100) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be < size")
    n = len(text)
    if strategy == "fixed":
        return [Chunk(text[s:e], s, e) for s, e in _fixed_spans(text, 0, n, size, overlap)]
    if strategy == "recursive":  # paragraphs -> sentences -> hard cuts
        base = _split(text, 0, n, _PARA)
        levels = [_SENT]
    elif strategy == "sentence":  # sentences only -> hard cuts
        base = _split(text, 0, n, _SENT)
        levels = []
    else:
        raise ValueError(f"Unknown chunking strategy '{strategy}'")
    units: list[Span] = []
    for b in base:
        units.extend(_expand(text, b, size, overlap, levels))
    return _pack(text, units, size, overlap)
