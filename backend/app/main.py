import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from app import db
from app.api import documents, evaluation, query
from app.core.config import get_settings
from app.core.errors import DuplicateDocument, InvalidDocument, LLMError
from app.core.logging import setup_logging

log = logging.getLogger(__name__)


def create_app() -> FastAPI:
    s = get_settings()
    setup_logging(s.log_level)
    db.init_db()
    app = FastAPI(title="RAG Lab", version="1.0.0",
                  description="Document Q&A with hybrid retrieval, reranking, citations and a built-in evaluation framework.")
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in s.cors_origins.split(",")],
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(InvalidDocument)
    async def _invalid(_: Request, e: InvalidDocument):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(DuplicateDocument)
    async def _dup(_: Request, e: DuplicateDocument):
        return JSONResponse({"detail": str(e), "existing_id": e.doc_id}, status_code=409)

    @app.exception_handler(LLMError)
    async def _llm(_: Request, e: LLMError):
        return JSONResponse({"detail": str(e)}, status_code=502)

    @app.get("/health", tags=["meta"])
    def health():
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    for r in (documents.router, query.router, evaluation.router):
        app.include_router(r)
    return app


app = create_app()
