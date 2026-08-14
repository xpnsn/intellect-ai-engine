from pydantic import BaseModel, Field, field_validator

from app.schemas.common import Difficulty, PracticeMode, RoadmapLevel


class StartSessionRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200, examples=["Spring Boot"])
    user_id: str | None = Field(default=None, description="Spring Boot user identifier")
    mode: PracticeMode = Field(default=PracticeMode.AI_GENERATED)
    starting_level: RoadmapLevel = Field(default=RoadmapLevel.BEGINNER)

    @field_validator("starting_level", mode="before")
    @classmethod
    def _normalize_starting_level(cls, value: RoadmapLevel | str) -> RoadmapLevel | str:
        if isinstance(value, str):
            normalized = value.strip().upper()
            if normalized == "ADVANCE":
                return "ADVANCED"
            return normalized
        return value


class StartSessionResponse(BaseModel):
    session_id: str
    topic: str
    mode: PracticeMode
    starting_level: RoadmapLevel
    difficulty: Difficulty
    current_concept: str
    message: str = "Session started"


class NextQuestionRequest(BaseModel):
    session_id: str


class QuestionOption(BaseModel):
    key: str  # "A", "B", "C", "D"
    text: str


class QuestionResponse(BaseModel):
    session_id: str
    question_id: str
    topic: str
    concept: str
    difficulty: Difficulty
    question: str
    options: list[QuestionOption]
    source: str = Field(description="'AI_GENERATED' or 'DOCUMENT'")


class EvaluateAnswerRequest(BaseModel):
    session_id: str
    question_id: str
    selected_option: str = Field(..., description="Option key submitted by the user, e.g. 'A'")


class EvaluateAnswerResponse(BaseModel):
    session_id: str
    question_id: str
    correct: bool
    correct_option: str
    explanation: str

    concept: str = Field(description="The concept this question targeted")
    concept_attempts: int
    concept_correct: int
    concept_accuracy: float
    concept_mastered: bool

    advanced: bool = Field(description="Whether the session moved to a new concept or difficulty")
    next_concept: str | None = Field(
        default=None, description="The concept the session is now on, if it advanced"
    )
    previous_difficulty: Difficulty
    new_difficulty: Difficulty
    topic_completed: bool = Field(
        default=False, description="True once every concept has been mastered at HARD difficulty"
    )

    total_answered: int
    total_correct: int


class RagQuestionRequest(BaseModel):
    session_id: str
    topic: str | None = Field(
        default=None, description="Optional focus query within the uploaded document"
    )
