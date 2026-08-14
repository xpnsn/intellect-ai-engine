from pydantic import BaseModel

from app.schemas.common import Difficulty, PracticeMode, RoadmapLevel


class SessionStateResponse(BaseModel):
    session_id: str
    topic: str
    mode: PracticeMode
    roadmap_level: RoadmapLevel
    difficulty: Difficulty
    current_concept: str
    current_concept_index: int
    completed_concepts: list[str]
    topic_completed: bool
    total_answered: int
    total_correct: int
    has_active_question: bool
    has_documents: bool


class SessionListItem(BaseModel):
    session_id: str
    topic: str
    mode: PracticeMode
    roadmap_level: RoadmapLevel
    difficulty: Difficulty
    current_concept: str
    total_answered: int


class DeleteSessionResponse(BaseModel):
    session_id: str
    deleted: bool
    message: str = "Session deleted"
