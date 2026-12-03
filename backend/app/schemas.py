import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.core.config import get_settings


class RetrievalConfig(BaseModel):
    """Fully describes one pipeline variant. Saved with every eval run for reproducibility."""

    embedding_model: str = Field(default_factory=lambda: get_settings().default_embedding_model)
    chunker: Literal["fixed", "recursive", "sentence"] = "recursive"
    chunk_size: int = Field(800, ge=100, le=4000, description="Max characters per chunk")
    chunk_overlap: int = Field(100, ge=0, le=1000)
    hybrid: bool = False
    rerank: bool = False
    reranker_model: str = Field(default_factory=lambda: get_settings().default_reranker_model)
    top_k: int = Field(5, ge=1, le=50)
    candidates: int = Field(30, ge=1, le=200, description="First-stage candidates fed to fusion/reranker")

    @model_validator(mode="after")
    def _check(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def index_key(self) -> str:
        """Identifies the (embedding model, chunking) combination = one Qdrant collection."""
        raw = f"{self.embedding_model}__{self.chunker}_{self.chunk_size}_{self.chunk_overlap}"
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    query: str
    config: RetrievalConfig
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float]
    gate_score: float | None = None
    passes_gate: bool = True


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    doc_ids: list[str] | None = Field(None, description="Restrict search to these documents")


class AskRequest(SearchRequest):
    pass


class Citation(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    filename: str
    page: int


class AskResponse(BaseModel):
    question: str
    answer: str
    answered: bool
    refusal_reason: str | None = None
    citations: list[Citation]
    retrieval: RetrievalResult
    llm_model: str | None = None


class DocumentOut(BaseModel):
    id: str
    filename: str
    sha256: str
    source: str
    size_bytes: int
    n_pages: int
    created_at: str


class EvalRunRequest(BaseModel):
    presets: list[str] = []
    configs: list[RetrievalConfig] = []
