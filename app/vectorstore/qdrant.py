"""
Thin wrapper around the Qdrant client.

Two collections are used:
  - "questions": stores embeddings of every question ever served, per session,
    used by duplicate_service for semantic duplicate detection.
  - "documents": stores embeddings of chunks from uploaded PDFs, per session,
    used by rag_service for retrieval-augmented question generation.
"""

import logging
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.config import get_settings

logger = logging.getLogger(__name__)

QUESTIONS_COLLECTION = "questions"
DOCUMENTS_COLLECTION = "documents"


class QdrantStore:
    def __init__(self) -> None:
        self.settings = get_settings()

        self.client = QdrantClient(
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key or None,
        )

        self.embedding_dim = self.settings.embedding_dimension

        self._ensure_collections()

    def _ensure_collections(self) -> None:
        existing = {
            c.name for c in self.client.get_collections().collections
        }

        for name in (QUESTIONS_COLLECTION, DOCUMENTS_COLLECTION):
            if name not in existing:
                logger.info(
                    "Creating Qdrant collection '%s' (dimension=%d)",
                    name,
                    self.embedding_dim,
                )

                self.client.create_collection(
                    collection_name=name,
                    vectors_config=qmodels.VectorParams(
                        size=self.embedding_dim,
                        distance=qmodels.Distance.COSINE,
                    ),
                )

    # ------------------------------------------------------------------
    # Question embeddings (duplicate detection)
    # ------------------------------------------------------------------

    def upsert_question(
        self,
        session_id: str,
        question_id: str,
        embedding: list[float],
        text: str,
        topic: str,
    ) -> None:
        self.client.upsert(
            collection_name=QUESTIONS_COLLECTION,
            points=[
                qmodels.PointStruct(
                    id=question_id,
                    vector=embedding,
                    payload={
                        "session_id": session_id,
                        "text": text,
                        "topic": topic,
                    },
                )
            ],
        )

    def find_similar_question(
        self,
        session_id: str,
        embedding: list[float],
        score_threshold: float,
    ) -> qmodels.ScoredPoint | None:
        results = self.client.search(
            collection_name=QUESTIONS_COLLECTION,
            query_vector=embedding,
            query_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="session_id",
                        match=qmodels.MatchValue(value=session_id),
                    )
                ]
            ),
            limit=1,
            score_threshold=score_threshold,
        )

        return results[0] if results else None

    # ------------------------------------------------------------------
    # Document embeddings (RAG)
    # ------------------------------------------------------------------

    def upsert_document_chunks(
        self,
        session_id: str,
        document_id: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int:
        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=embeddings[i],
                payload={
                    "session_id": session_id,
                    "document_id": document_id,
                    "chunk_index": i,
                    "text": chunks[i],
                },
            )
            for i in range(len(chunks))
        ]

        self.client.upsert(
            collection_name=DOCUMENTS_COLLECTION,
            points=points,
        )

        return len(points)

    def search_document_chunks(
        self,
        session_id: str,
        query_embedding: list[float],
        top_k: int,
    ) -> list[str]:
        results = self.client.search(
            collection_name=DOCUMENTS_COLLECTION,
            query_vector=query_embedding,
            query_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="session_id",
                        match=qmodels.MatchValue(value=session_id),
                    )
                ]
            ),
            limit=top_k,
        )

        return [result.payload["text"] for result in results]

    def has_documents(self, session_id: str) -> bool:
        results, _ = self.client.scroll(
            collection_name=DOCUMENTS_COLLECTION,
            scroll_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="session_id",
                        match=qmodels.MatchValue(value=session_id),
                    )
                ]
            ),
            limit=1,
        )

        return len(results) > 0

    def delete_session_data(self, session_id: str) -> None:
        for collection in (QUESTIONS_COLLECTION, DOCUMENTS_COLLECTION):
            self.client.delete(
                collection_name=collection,
                points_selector=qmodels.FilterSelector(
                    filter=qmodels.Filter(
                        must=[
                            qmodels.FieldCondition(
                                key="session_id",
                                match=qmodels.MatchValue(value=session_id),
                            )
                        ]
                    )
                ),
            )


@lru_cache
def get_qdrant_store() -> QdrantStore:
    return QdrantStore()