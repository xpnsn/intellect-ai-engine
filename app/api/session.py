from fastapi import APIRouter, Depends

from app.models.session_store import get_session_store
from app.core.security import require_internal_key
from app.schemas.session import DeleteSessionResponse, SessionListItem, SessionStateResponse
from app.vectorstore.qdrant import get_qdrant_store

router = APIRouter(prefix="/session", tags=["session"], dependencies=[Depends(require_internal_key)])


@router.get("/{session_id}", response_model=SessionStateResponse)
def get_session_state(session_id: str) -> SessionStateResponse:
    store = get_session_store()
    session = store.get(session_id)
    qstore = get_qdrant_store()

    return SessionStateResponse(
        session_id=session.session_id,
        topic=session.topic,
        mode=session.mode,
        roadmap_level=session.roadmap_level,
        difficulty=session.difficulty,
        current_concept=session.current_concept,
        current_concept_index=session.current_concept_index,
        completed_concepts=session.completed_concepts,
        topic_completed=session.topic_completed,
        total_answered=session.total_answered,
        total_correct=session.total_correct,
        has_active_question=session.pending_question is not None,
        has_documents=qstore.has_documents(session.session_id),
    )


@router.get("", response_model=list[SessionListItem])
def list_sessions() -> list[SessionListItem]:
    store = get_session_store()
    return [
        SessionListItem(
            session_id=s.session_id,
            topic=s.topic,
            mode=s.mode,
            roadmap_level=s.roadmap_level,
            difficulty=s.difficulty,
            current_concept=s.current_concept,
            total_answered=s.total_answered,
        )
        for s in store.list_all()
    ]


@router.delete("/{session_id}", response_model=DeleteSessionResponse)
def delete_session(session_id: str) -> DeleteSessionResponse:
    store = get_session_store()
    deleted = store.delete(session_id)
    if deleted:
        get_qdrant_store().delete_session_data(session_id)
    return DeleteSessionResponse(session_id=session_id, deleted=deleted)
