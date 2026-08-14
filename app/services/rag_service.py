"""
Retrieval-Augmented Generation orchestration.

Upload flow:  PDF -> extract text -> chunk -> embed -> store in Qdrant
Practice flow: topic/query -> embed -> similarity search -> relevant chunks -> Gemini
"""

import logging
import uuid

from app.core.config import get_settings
from app.core.exceptions import NoDocumentContextError
from app.services import embedding_service, pdf_service
from app.vectorstore.qdrant import get_qdrant_store

logger = logging.getLogger(__name__)


def ingest_pdf(session_id: str, file_bytes: bytes) -> tuple[str, int]:
    settings = get_settings()
    text = pdf_service.extract_text(file_bytes)
    chunks = pdf_service.chunk_text(text, settings.chunk_size, settings.chunk_overlap)

    logger.info(
        "Extracted %d chunks from uploaded PDF for session %s (chunk_size=%d, chunk_overlap=%d)",
        len(chunks),
        session_id,
        settings.chunk_size,
        settings.chunk_overlap,
    )

    embeddings = embedding_service.embed_batch(chunks, task_type="RETRIEVAL_DOCUMENT")

    if len(chunks) != len(embeddings):
        raise RuntimeError(
            f"Embedding count mismatch: {len(chunks)} chunks, "
            f"{len(embeddings)} embeddings"
        )
    
    document_id = str(uuid.uuid4())
    store = get_qdrant_store()
    count = store.upsert_document_chunks(session_id, document_id, chunks, embeddings)
    logger.info("Indexed %d chunks for session %s (document %s)", count, session_id, document_id)
    return document_id, count


def retrieve_context(session_id: str, query: str, top_k: int | None = None) -> list[str]:
    settings = get_settings()
    store = get_qdrant_store()

    if not store.has_documents(session_id):
        raise NoDocumentContextError(
            f"No uploaded documents found for session '{session_id}'. Upload a PDF via /upload first."
        )

    query_embedding = embedding_service.embed_text(query, task_type="RETRIEVAL_QUERY")
    chunks = store.search_document_chunks(session_id, query_embedding, top_k or settings.rag_top_k)

    if not chunks:
        raise NoDocumentContextError("No relevant document context found for this query")

    return chunks
