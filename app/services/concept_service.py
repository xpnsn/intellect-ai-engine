"""
Concept-driven adaptive learning progression.

This service owns every *pedagogical* decision so Gemini never has to:
  - Generating a topic's concept roadmap once, and reusing it forever after
    (Task 1 & 2).
  - Tracking which concept a session is currently on (Task 3).
  - Recording per-concept, per-difficulty mastery stats (Task 4).
  - Deciding when a concept is mastered and advancing to the next one, and
    once every concept in the roadmap is mastered, escalating difficulty and
    looping back through the roadmap at the new difficulty (Task 6 & 7).

Gemini is only ever asked to (a) produce the roadmap once, and (b) generate a
question for the concept this service tells it to -- see gemini_service.
"""

import logging
import threading
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.core.exceptions import RoadmapGenerationError
from app.models.session_store import SessionState
from app.schemas.common import Difficulty, RoadmapLevel
from app.services import gemini_service

logger = logging.getLogger(__name__)


@dataclass
class RoadmapConcept:
    name: str
    order: int


@dataclass
class Roadmap:
    topic: str
    level: RoadmapLevel
    concepts: list[RoadmapConcept] = field(default_factory=list)


class RoadmapStore:
    """In-memory roadmap storage, keyed by normalized topic + roadmap level.

    A roadmap is generated once per topic and reused for every future session
    on that topic (Task 2). For a production deployment with multiple worker
    processes, replace this with a persistent table -- suggested schema:
    roadmaps(id, topic, concept_name, concept_order) -- so it survives
    restarts and is shared across workers, matching session_store's note.
    """

    def __init__(self) -> None:
        self._roadmaps: dict[str, Roadmap] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(topic: str, level: RoadmapLevel) -> str:
        return f"{topic.strip().lower()}::{level.value}"

    def get(self, topic: str, level: RoadmapLevel) -> Roadmap | None:
        with self._lock:
            return self._roadmaps.get(self._key(topic, level))

    def save(self, roadmap: Roadmap) -> None:
        with self._lock:
            self._roadmaps[self._key(roadmap.topic, roadmap.level)] = roadmap


_roadmap_store: RoadmapStore | None = None
_roadmap_store_lock = threading.Lock()


def get_roadmap_store() -> RoadmapStore:
    global _roadmap_store
    if _roadmap_store is None:
        with _roadmap_store_lock:
            if _roadmap_store is None:
                _roadmap_store = RoadmapStore()
    return _roadmap_store


def get_or_create_roadmap(topic: str, level: RoadmapLevel) -> Roadmap:
    """Look up the persisted roadmap for (`topic`, `level`) (Task 2); generate
    it via Gemini only the first time it's requested for this combination
    (Task 1)."""
    store = get_roadmap_store()
    existing = store.get(topic, level)
    if existing is not None:
        return existing

    logger.info("No roadmap found for topic '%s' at level '%s' -- generating one", topic, level.value)
    raw = gemini_service.generate_roadmap(topic, level)

    raw_concepts = raw.get("concepts") or []
    concepts = sorted(
        (RoadmapConcept(name=c["name"], order=c["order"]) for c in raw_concepts),
        key=lambda c: c.order,
    )
    if not concepts:
        raise RoadmapGenerationError(f"Gemini returned an empty roadmap for topic '{topic}'")

    roadmap = Roadmap(topic=topic, level=level, concepts=concepts)
    store.save(roadmap)
    logger.info(
        "Generated and stored roadmap for topic '%s' at level '%s' (%d concepts)",
        topic,
        level.value,
        len(concepts),
    )
    return roadmap


def init_session_concept(session: SessionState) -> None:
    """Point a freshly-started session at the first concept of its topic's
    roadmap (Task 3)."""
    roadmap = get_or_create_roadmap(session.topic, session.roadmap_level)
    session.current_concept_index = 0
    session.current_concept = roadmap.concepts[0].name
    session.completed_concepts = []


def _progress_key(concept: str, difficulty: Difficulty) -> str:
    # Mastery is tracked separately per difficulty level so a concept must be
    # re-mastered with progressively harder questions each time it's revisited
    # (Task 7), rather than being permanently "done" after the first pass.
    return f"{difficulty.value}::{concept}"


def record_answer(session: SessionState, was_correct: bool) -> dict:
    """Update mastery stats for the session's current concept + difficulty
    (Task 4). Returns the updated stats dict."""
    settings = get_settings()
    key = _progress_key(session.current_concept, session.difficulty)
    stats = session.concept_progress.setdefault(
        key, {"attempts": 0, "correct": 0, "accuracy": 0.0, "mastered": False}
    )

    stats["attempts"] += 1
    if was_correct:
        stats["correct"] += 1
    stats["accuracy"] = round((stats["correct"] / stats["attempts"]) * 100, 2)
    stats["mastered"] = (
        stats["attempts"] >= settings.concept_mastery_min_attempts
        and stats["accuracy"] >= settings.concept_mastery_accuracy_threshold
    )
    return stats


def advance_if_mastered(session: SessionState) -> bool:
    """If the current concept is mastered at the current difficulty, move the
    session to the next concept (Task 6). Once every concept in the roadmap has
    been mastered at this difficulty, escalate to the next difficulty and loop
    back through the roadmap from the start (Task 7); once HARD is fully
    mastered, mark the topic complete.

    Returns True if the session advanced (concept or difficulty change).
    """
    key = _progress_key(session.current_concept, session.difficulty)
    stats = session.concept_progress.get(key)
    if stats is None or not stats["mastered"]:
        return False

    roadmap = get_or_create_roadmap(session.topic, session.roadmap_level)

    if session.current_concept not in session.completed_concepts:
        session.completed_concepts.append(session.current_concept)

    next_index = session.current_concept_index + 1
    if next_index < len(roadmap.concepts):
        session.current_concept_index = next_index
        session.current_concept = roadmap.concepts[next_index].name
        return True

    # All concepts completed at this difficulty.
    if session.difficulty == Difficulty.HARD:
        session.topic_completed = True
        return True

    session.difficulty = Difficulty.from_rank(session.difficulty.rank + 1)
    session.current_concept_index = 0
    session.current_concept = roadmap.concepts[0].name
    session.completed_concepts = []
    logger.info(
        "Session %s mastered every concept -- escalating to %s difficulty",
        session.session_id,
        session.difficulty.value,
    )
    return True


def current_concept_stats(session: SessionState) -> dict:
    key = _progress_key(session.current_concept, session.difficulty)
    return session.concept_progress.get(
        key, {"attempts": 0, "correct": 0, "accuracy": 0.0, "mastered": False}
    )
