import logging
import re
from functools import lru_cache

log = logging.getLogger(__name__)


class OverlapReranker:
    """Model name 'fake': fraction of query tokens present in the passage. Test-only."""

    def predict(self, query: str, texts: list[str]) -> list[float]:
        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", t.lower()))) / max(1, len(q)) for t in texts]


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        log.info("Loading reranker %s", model_name)
        self.model = CrossEncoder(model_name)

    def predict(self, query: str, texts: list[str]) -> list[float]:
        # Sigmoid-activated for single-label cross-encoders: scores in (0, 1).
        return [float(s) for s in self.model.predict([(query, t) for t in texts], show_progress_bar=False)]


@lru_cache(maxsize=2)
def get_reranker(model_name: str):
    return OverlapReranker() if model_name == "fake" else CrossEncoderReranker(model_name)
