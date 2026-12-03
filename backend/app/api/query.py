from fastapi import APIRouter

from app.evaluation.presets import PRESETS
from app.generation.answer import ask
from app.retrieval.pipeline import retrieve
from app.schemas import AskRequest, AskResponse, RetrievalResult, SearchRequest

router = APIRouter(tags=["query"])


@router.post("/search", response_model=RetrievalResult)
def search(req: SearchRequest):
    """Retrieval only (no LLM). Returns per-stage scores/ranks/timings for debugging."""
    return retrieve(req.query, req.config, req.doc_ids)


@router.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    """Retrieval + grounded generation with citations; refuses when context is insufficient."""
    return ask(req)


@router.get("/configs/presets")
def presets():
    return PRESETS
