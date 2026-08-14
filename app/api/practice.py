import logging
import uuid

from fastapi import APIRouter, Depends

from app.core.config import get_settings
from app.core.security import require_internal_key
from app.core.exceptions import NoQuestionAvailableError, QuestionGenerationError, TopicCompletedError
from app.models.session_store import PendingQuestion, get_session_store
from app.schemas.common import PracticeMode
from app.schemas.practice import (
    EvaluateAnswerRequest,
    EvaluateAnswerResponse,
    NextQuestionRequest,
    QuestionOption,
    QuestionResponse,
    RagQuestionRequest,
    StartSessionRequest,
    StartSessionResponse,
)
from app.services import concept_service, duplicate_service, gemini_service, rag_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/practice", tags=["practice"], dependencies=[Depends(require_internal_key)])


def _generate_unique_question(
    session_id: str, topic: str, concept: str, difficulty, context_chunks: list[str] | None
) -> dict:
    """Generate a question for the given (application-chosen) concept, regenerating
    on semantic duplicates up to the configured max attempts, then index it in
    Qdrant so future questions can be checked against it."""
    settings = get_settings()
    avoid: list[str] = []

    for attempt in range(1, settings.max_regeneration_attempts + 1):
        if context_chunks is not None:
            raw = gemini_service.generate_rag_question(
                context_chunks, concept, difficulty, topic=topic, avoid=avoid
            )
        else:
            raw = gemini_service.generate_ai_question(topic, concept, difficulty, avoid=avoid)

        logger.info(
            "Generated question for session %s (attempt %d/%d): %s",
            session_id,
            attempt,
            settings.max_regeneration_attempts,
            raw["question"],
        )

        is_dup, embedding = duplicate_service.is_duplicate(
            session_id, raw["question"], settings.duplicate_similarity_threshold
        )
        if not is_dup:
            duplicate_service.index_question(session_id, raw["question"], topic, embedding)
            return raw

        logger.info(
            "Regenerating question for session %s (attempt %d/%d, duplicate detected)",
            session_id,
            attempt,
            settings.max_regeneration_attempts,
        )
        avoid.append(raw["question"])

    # Exhausted attempts: index the last one anyway and return it rather than failing the request.
    duplicate_service.index_question(session_id, raw["question"], topic, embedding)
    return raw


@router.post("/start", response_model=StartSessionResponse)
def start_session(req: StartSessionRequest) -> StartSessionResponse:
    store = get_session_store()
    session = store.create(
        topic=req.topic,
        mode=req.mode,
        user_id=req.user_id,
        roadmap_level=req.starting_level,
    )
    concept_service.init_session_concept(session)
    return StartSessionResponse(
        session_id=session.session_id,
        topic=session.topic,
        mode=session.mode,
        starting_level=session.roadmap_level,
        difficulty=session.difficulty,
        current_concept=session.current_concept,
    )


@router.post("/question", response_model=QuestionResponse)
def next_question(req: NextQuestionRequest) -> QuestionResponse:
    store = get_session_store()
    session = store.get(req.session_id)

    if session.topic_completed:
        raise TopicCompletedError()

    logger.info(
        "Generating next question for session %s (topic=%s, concept=%s, difficulty=%s)",
        session.session_id, session.topic, session.current_concept, session.difficulty,
    )

    try:
        raw = _generate_unique_question(
            session.session_id,
            session.topic,
            session.current_concept,
            session.difficulty,
            context_chunks=None,
        )

        logger.info("Generated question for session %s: %s", session.session_id, raw["question"])
    except Exception as exc:  # noqa: BLE001
        raise QuestionGenerationError(str(exc)) from exc

    question_id = str(uuid.uuid4())
    session.pending_question = PendingQuestion(
        question_id=question_id,
        question=raw["question"],
        options=raw["options"],
        correct_option=raw["correct_option"],
        explanation=raw["explanation"],
        source="AI_GENERATED",
    )

    return QuestionResponse(
        session_id=session.session_id,
        question_id=question_id,
        topic=session.topic,
        concept=session.current_concept,
        difficulty=session.difficulty,
        question=raw["question"],
        options=[QuestionOption(key=k, text=v) for k, v in raw["options"].items()],
        source="AI_GENERATED",
    )


@router.post("/rag", response_model=QuestionResponse)
def rag_question(req: RagQuestionRequest) -> QuestionResponse:
    store = get_session_store()
    session = store.get(req.session_id)

    if session.topic_completed:
        raise TopicCompletedError()

    # Retrieve using the current learning concept, not the whole topic (Task 8),
    # so retrieved chunks are directly relevant to what the learner is on right now.
    query = req.topic or session.current_concept
    context_chunks = rag_service.retrieve_context(session.session_id, query)

    try:
        raw = _generate_unique_question(
            session.session_id,
            session.topic,
            session.current_concept,
            session.difficulty,
            context_chunks=context_chunks,
        )
    except Exception as exc:  # noqa: BLE001
        raise QuestionGenerationError(str(exc)) from exc

    question_id = str(uuid.uuid4())
    session.pending_question = PendingQuestion(
        question_id=question_id,
        question=raw["question"],
        options=raw["options"],
        correct_option=raw["correct_option"],
        explanation=raw["explanation"],
        source="DOCUMENT",
    )
    session.mode = PracticeMode.RAG

    return QuestionResponse(
        session_id=session.session_id,
        question_id=question_id,
        topic=session.topic,
        concept=session.current_concept,
        difficulty=session.difficulty,
        question=raw["question"],
        options=[QuestionOption(key=k, text=v) for k, v in raw["options"].items()],
        source="DOCUMENT",
    )


@router.post("/evaluate", response_model=EvaluateAnswerResponse)
def evaluate_answer(req: EvaluateAnswerRequest) -> EvaluateAnswerResponse:
    store = get_session_store()
    session = store.get(req.session_id)

    pending = session.pending_question
    if pending is None or pending.question_id != req.question_id:
        raise NoQuestionAvailableError(
            "No matching pending question for this session. Call /practice/question or /practice/rag first."
        )

    previous_difficulty = session.difficulty
    correct = req.selected_option.strip().upper() == pending.correct_option

    session.total_answered += 1
    if correct:
        session.total_correct += 1

    stats = concept_service.record_answer(session, was_correct=correct)
    previous_concept = session.current_concept
    advanced = concept_service.advance_if_mastered(session)
    session.pending_question = None  # question consumed

    return EvaluateAnswerResponse(
        session_id=session.session_id,
        question_id=req.question_id,
        correct=correct,
        correct_option=pending.correct_option,
        explanation=pending.explanation,
        concept=previous_concept,
        concept_attempts=stats["attempts"],
        concept_correct=stats["correct"],
        concept_accuracy=stats["accuracy"],
        concept_mastered=stats["mastered"],
        advanced=advanced,
        next_concept=session.current_concept if advanced and not session.topic_completed else None,
        previous_difficulty=previous_difficulty,
        new_difficulty=session.difficulty,
        topic_completed=session.topic_completed,
        total_answered=session.total_answered,
        total_correct=session.total_correct,
    )
