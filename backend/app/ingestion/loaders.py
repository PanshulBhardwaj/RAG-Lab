import re
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import InvalidDocument


@dataclass
class Page:
    number: int  # 1-based
    text: str


def _clean(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def load_pages(path: Path) -> list[Page]:
    """Extract text per page so page numbers survive into chunk metadata.
    Chunk char offsets are relative to Page.text, so this function must be deterministic."""
    ext = path.suffix.lower()
    if ext == ".txt":
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        pages = [Page(1, _clean(text))]
    elif ext == ".pdf":
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(path)
            pages = [Page(i + 1, _clean(p.get_text("text"))) for i, p in enumerate(doc)]
            doc.close()
        except Exception as e:
            raise InvalidDocument(f"Could not read PDF: {e}") from e
    else:
        raise InvalidDocument(f"Unsupported file type '{ext}'. Use .pdf or .txt")

    pages = [p for p in pages if re.search(r"\S", p.text)]
    if not pages:
        raise InvalidDocument("No extractable text (scanned PDF? OCR is not supported)")
    return pages
