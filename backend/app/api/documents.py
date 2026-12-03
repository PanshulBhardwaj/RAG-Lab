from fastapi import APIRouter, HTTPException, UploadFile

from app import indexing
from app.core.config import get_settings
from app.core.errors import InvalidDocument
from app.schemas import DocumentOut

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=201,
             responses={409: {"description": "Duplicate"}, 422: {"description": "Invalid file"}})
async def upload(file: UploadFile):
    """Upload a PDF or TXT. Duplicates (same SHA-256) are rejected with 409."""
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise InvalidDocument(f"File exceeds {get_settings().max_upload_mb} MB limit")
    return indexing.ingest_bytes(file.filename or "unnamed", data)


@router.get("", response_model=list[DocumentOut])
def list_docs():
    return indexing.list_documents("upload")


@router.delete("/{doc_id}", status_code=204)
def delete(doc_id: str):
    if not indexing.delete_document(doc_id):
        raise HTTPException(404, "Document not found")
