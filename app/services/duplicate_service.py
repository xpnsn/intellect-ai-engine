"""
Semantic duplicate detection.

Question -> Embedding -> Vector similarity search (scoped to the session) ->
Duplicate? -> Yes: caller regenerates -> No: index it and return.
"""

import logging
import uuid

from app.services import embedding_service
from app.vectorstore.qdrant import get_qdrant_store

logger = logging.getLogger(__name__)


def is_duplicate(session_id: str, question_text: str, threshold: float) -> tuple[bool, list[float]]:
    """Returns (is_duplicate, embedding) so the caller can reuse the embedding to index."""
    store = get_qdrant_store()
    embedding = embedding_service.embed_text(question_text, task_type="RETRIEVAL_DOCUMENT")
    match = store.find_similar_question(session_id, embedding, score_threshold=threshold)
    if match is not None:
        logger.info(
            "Duplicate question detected for session %s (score=%.3f)", session_id, match.score
        )
        return True, embedding
    return False, embedding


def index_question(session_id: str, question_text: str, topic: str, embedding: list[float]) -> str:
    store = get_qdrant_store()
    question_id = str(uuid.uuid4())
    store.upsert_question(session_id, question_id, embedding, question_text, topic)
    return question_id
