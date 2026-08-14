from pydantic import BaseModel


class UploadResponse(BaseModel):
    session_id: str
    document_id: str
    filename: str
    chunks_indexed: int
    message: str = "Document processed and indexed successfully"
