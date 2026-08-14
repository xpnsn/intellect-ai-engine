"""
In-memory session state.

This holds ephemeral per-session practice state (current difficulty, streaks,
the currently-pending question + its answer key). It intentionally does NOT
hold document text or embeddings -- those live in Qdrant.

For a production deployment with multiple worker processes, replace this with
Redis (same interface) so state is shared across workers.
"""

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.core.exceptions import SessionNotFoundError
from app.schemas.common import Difficulty, PracticeMode, RoadmapLevel


@dataclass
class PendingQuestion:
    question_id: str
    question: str
    options: dict[str, str]  # key -> text, e.g. {"A": "...", "B": "..."}
    correct_option: str
    explanation: str
    source: str  # "AI_GENERATED" or "DOCUMENT"


@dataclass
class SessionState:
    session_id: str
    topic: str
    mode: PracticeMode
    user_id: str | None = None
    roadmap_level: RoadmapLevel = RoadmapLevel.BEGINNER
    difficulty: Difficulty = Difficulty.EASY

    # Concept-driven learning progression (see app/services/concept_service.py).
    # current_concept/current_concept_index point at the roadmap entry currently
    # being practiced; completed_concepts holds the concepts finished during the
    # *current* difficulty pass (it resets when difficulty escalates, since every
    # concept gets revisited at each difficulty level); concept_progress tracks
    # attempts/correct/accuracy/mastered per "difficulty::concept" key.
    current_concept: str = ""
    current_concept_index: int = 0
    completed_concepts: list[str] = field(default_factory=list)
    concept_progress: dict[str, dict] = field(default_factory=dict)
    topic_completed: bool = False

    total_answered: int = 0
    total_correct: int = 0
    pending_question: PendingQuestion | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    def create(
        self,
        topic: str,
        mode: PracticeMode,
        user_id: str | None = None,
        roadmap_level: RoadmapLevel = RoadmapLevel.BEGINNER,
    ) -> SessionState:
        session_id = str(uuid.uuid4())
        state = SessionState(
            session_id=session_id,
            topic=topic,
            mode=mode,
            user_id=user_id,
            roadmap_level=roadmap_level,
            difficulty=roadmap_level.to_difficulty(),
        )
        with self._lock:
            self._sessions[session_id] = state
        return state

    def get(self, session_id: str) -> SessionState:
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            raise SessionNotFoundError(f"No session found with id '{session_id}'")
        return state

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def list_all(self) -> list[SessionState]:
        with self._lock:
            return list(self._sessions.values())


_store: SessionStore | None = None
_store_lock = threading.Lock()


def get_session_store() -> SessionStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = SessionStore()
    return _store
