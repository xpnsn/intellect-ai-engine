import logging

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.core.exceptions import DocumentProcessingError
from app.core.security import require_internal_key
from app.models.session_store import get_session_store
from app.schemas.upload import UploadResponse
from app.services import rag_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["upload"], dependencies=[Depends(require_internal_key)])

_ALLOWED_CONTENT_TYPES = {"application/pdf"}
_MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    session_id: str = Form(..., description="Existing practice session id"),
    file: UploadFile = File(...),
) -> UploadResponse:
    # Validates the session exists before doing any expensive work.
    store = get_session_store()
    session = store.get(session_id)

    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise DocumentProcessingError(f"Unsupported file type '{file.content_type}'. Only PDF is supported.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise DocumentProcessingError("Uploaded file is empty")
    if len(file_bytes) > _MAX_FILE_SIZE_BYTES:
        raise DocumentProcessingError("Uploaded file exceeds the 20MB size limit")

    document_id, chunk_count = rag_service.ingest_pdf(session.session_id, file_bytes)

    return UploadResponse(
        session_id=session.session_id,
        document_id=document_id,
        filename=file.filename or "unknown.pdf",
        chunks_indexed=chunk_count,
    )
