import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvalQuestion:
    id: str
    question: str
    doc: str | None
    evidence: list[dict]  # [{"page": int, "text": str}]
    answerable: bool


def load_dataset(path: Path) -> list[EvalQuestion]:
    qs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            qs.append(EvalQuestion(d["id"], d["question"], d.get("doc"), d.get("evidence", []), d["answerable"]))
    return qs


def locate(page_text: str, evidence: str) -> tuple[int, int] | None:
    """Find evidence in page text, tolerant to whitespace/line-break differences (common in PDFs)."""
    pattern = r"\s+".join(re.escape(tok) for tok in evidence.split())
    m = re.search(pattern, page_text)
    return (m.start(), m.end()) if m else None
