import logging

import fitz  # PyMuPDF

from app.core.exceptions import DocumentProcessingError

logger = logging.getLogger(__name__)


def extract_text(file_bytes: bytes) -> str:
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            pages = [page.get_text() for page in doc]
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to extract text from PDF")
        raise DocumentProcessingError("Could not read the uploaded PDF") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise DocumentProcessingError(
            "No extractable text found in the PDF (it may be a scanned/image-only document)"
        )
    return text


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Simple sliding-window character chunker with overlap, splitting on whitespace
    boundaries where possible to avoid cutting words in half."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks
