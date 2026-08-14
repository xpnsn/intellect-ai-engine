"""
Wraps the Google Gemini API for MCQ generation.

Uses response_mime_type="application/json" with an explicit schema so we get
back structured, parseable output instead of free-form text.
"""

import json
import logging

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.core.exceptions import QuestionGenerationError, RoadmapGenerationError
from app.schemas.common import Difficulty, RoadmapLevel

logger = logging.getLogger(__name__)

_QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "options": {
            "type": "object",
            "properties": {
                "A": {"type": "string"},
                "B": {"type": "string"},
                "C": {"type": "string"},
                "D": {"type": "string"},
            },
            "required": ["A", "B", "C", "D"],
        },
        "correct_option": {"type": "string", "enum": ["A", "B", "C", "D"]},
        "explanation": {"type": "string"},
    },
    "required": ["question", "options", "correct_option", "explanation"],
}

_ROADMAP_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "order": {"type": "integer"},
                },
                "required": ["name", "order"],
            },
        },
    },
    "required": ["topic", "concepts"],
}

_configured = False


def _configure() -> None:
    global _configured
    if not _configured:
        settings = get_settings()
        if not settings.gemini_api_key:
            logger.warning("GEMINI_API_KEY is not set -- Gemini calls will fail.")
        client = genai.Client(api_key=settings.gemini_api_key)
        _configured = True


def _build_ai_practice_prompt(
    topic: str, concept: str, difficulty: Difficulty, avoid: list[str]
) -> str:

    avoid_block = ""
    if avoid:
        bullet_list = "\n".join(f"- {q}" for q in avoid[:10])
        avoid_block = (
            "\nDo NOT repeat or closely rephrase any of these previously-asked questions:\n"
            f"{bullet_list}\n"
        )
    return (
        "You are an expert quiz setter. Generate ONE multiple-choice question.\n\n"
        f"Topic:\n{topic}\n\n"
        f"Concept:\n{concept}\n\n"
        f"Difficulty:\n{difficulty.value}\n\n"
        "Rules:\n"
        "- The question MUST test understanding of the given Concept specifically, "
        "not the Topic in general. Do not choose a different concept.\n"
        "- Exactly 4 options (A, B, C, D), only one correct.\n"
        "- Options must be plausible and similar in length; avoid obvious giveaways.\n"
        "- Keep the question self-contained and unambiguous.\n"
        "- Provide a concise (1-2 sentence) explanation for the correct answer.\n"
        f"{avoid_block}"
        "Return valid JSON only.\n"
    )


def _build_rag_prompt(
    topic: str | None,
    concept: str,
    context_chunks: list[str],
    difficulty: Difficulty,
    avoid: list[str],
) -> str:
    context = "\n---\n".join(context_chunks)
    focus = f" on the topic '{topic}'" if topic else ""
    avoid_block = ""
    if avoid:
        bullet_list = "\n".join(f"- {q}" for q in avoid[:10])
        avoid_block = (
            "\nDo NOT repeat or closely rephrase any of these previously-asked questions:\n"
            f"{bullet_list}\n"
        )
    return (
        "You are an expert quiz setter. Using ONLY the study material context below, "
        f"generate ONE multiple-choice question{focus} at {difficulty.value} difficulty.\n\n"
        f"Concept:\n{concept}\n\n"
        "The question MUST test understanding of the given Concept specifically -- do not "
        "choose a different concept, even if the context covers several. "
        "The question and correct answer MUST be answerable strictly from the given context. "
        "Do not use outside knowledge.\n"
        "Rules:\n"
        "- Exactly 4 options (A, B, C, D), only one correct.\n"
        "- Options must be plausible and similar in length.\n"
        "- Provide a concise explanation citing the relevant part of the context.\n"
        f"{avoid_block}\n"
        f"--- STUDY MATERIAL CONTEXT ---\n{context}\n--- END CONTEXT ---\n"
    )


def _build_roadmap_prompt(topic: str, level: RoadmapLevel) -> str:
    level_rules = {
        RoadmapLevel.BEGINNER: (
            "Design this roadmap for a beginner with little to no prior background in the topic. "
            "Use foundational concepts and plain terminology."
        ),
        RoadmapLevel.INTERMEDIATE: (
            "Design this roadmap for an intermediate learner who already knows the basics. "
            "Skip elementary concepts and focus on practical depth and integration."
        ),
        RoadmapLevel.ADVANCED: (
            "Design this roadmap for an advanced learner with strong fundamentals. "
            "Focus on expert-level concepts, tradeoffs, architecture, optimization, and edge cases."
        ),
    }[level]
    return (
        "You are an expert curriculum designer. Break the topic below down into an "
        "ordered sequence of key concepts this learner must master.\n\n"
        f"Topic:\n{topic}\n\n"
        f"Learner Level:\n{level.value}\n\n"
        f"{level_rules}\n\n"
        "Rules:\n"
        "- Return between 4 and 10 concepts.\n"
        "- Each concept name should be short (2-5 words) and must not overlap with "
        "the others.\n"
        "- Assign each concept a 1-based 'order' matching its position in the sequence.\n"
        "Return valid JSON only.\n"
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def _call_gemini(prompt: str, schema: dict | None = None) -> dict:
    settings = get_settings()

    logger.info("Using model: %s", settings.gemini_model)
    logger.info("Calling Gemini with prompt:\n%s", prompt)

    client = genai.Client(api_key=settings.gemini_api_key)

    try:
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema or _QUESTION_SCHEMA,
                temperature=0.9,
            ),
        )

        logger.info("=== Gemini Raw Response ===")
        logger.info("%s", response)

        if hasattr(response, "text"):
            logger.info("Response text:\n%s", response.text)

        if not getattr(response, "text", None):
            raise QuestionGenerationError(
                "Gemini returned an empty response."
            )

        return json.loads(response.text)

    except Exception as e:
        import traceback

        logger.error("========== GEMINI EXCEPTION ==========")
        logger.error("Exception Type: %s", type(e).__name__)
        logger.error("Exception: %s", str(e))
        logger.error(traceback.format_exc())

        raise

def generate_ai_question(
    topic: str, concept: str, difficulty: Difficulty, avoid: list[str] | None = None
) -> dict:
    """Generate a question purely from the LLM's own knowledge of `topic`.

    `concept` is decided entirely by the application (see concept_service) --
    Gemini is only ever told which concept to write a question about.
    """
    prompt = _build_ai_practice_prompt(topic, concept, difficulty, avoid or [])
    logger.info("Generated AI practice prompt:\n%s", prompt)
    try:
        return _call_gemini(prompt)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gemini AI-practice question generation failed")
        raise QuestionGenerationError(str(exc)) from exc


def generate_rag_question(
    context_chunks: list[str],
    concept: str,
    difficulty: Difficulty,
    topic: str | None = None,
    avoid: list[str] | None = None,
) -> dict:
    """Generate a question strictly grounded in the provided document context,
    targeting the application-chosen `concept`."""
    prompt = _build_rag_prompt(topic, concept, context_chunks, difficulty, avoid or [])
    try:
        return _call_gemini(prompt)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gemini RAG question generation failed")
        raise QuestionGenerationError(str(exc)) from exc


def generate_roadmap(topic: str, level: RoadmapLevel) -> dict:
    """Generate an ordered concept roadmap for (`topic`, `level`) (Task 1).

    Called once per topic+level -- the application (concept_service) is
    responsible for persisting and reusing the result rather than calling
    this again.
    """
    prompt = _build_roadmap_prompt(topic, level)
    logger.info("Generated roadmap prompt:\n%s", prompt)
    try:
        return _call_gemini(prompt, schema=_ROADMAP_SCHEMA)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Gemini roadmap generation failed")
        raise RoadmapGenerationError(str(exc)) from exc