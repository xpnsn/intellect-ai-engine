from enum import Enum


class Difficulty(str, Enum):
    EASY = "EASY"
    MEDIUM = "MEDIUM"
    HARD = "HARD"

    @property
    def rank(self) -> int:
        return {"EASY": 0, "MEDIUM": 1, "HARD": 2}[self.value]

    @classmethod
    def from_rank(cls, rank: int) -> "Difficulty":
        rank = max(0, min(2, rank))
        return [cls.EASY, cls.MEDIUM, cls.HARD][rank]


class RoadmapLevel(str, Enum):
    BEGINNER = "BEGINNER"
    INTERMEDIATE = "INTERMEDIATE"
    ADVANCED = "ADVANCED"

    def to_difficulty(self) -> Difficulty:
        return {
            self.BEGINNER: Difficulty.EASY,
            self.INTERMEDIATE: Difficulty.MEDIUM,
            self.ADVANCED: Difficulty.HARD,
        }[self]


class PracticeMode(str, Enum):
    AI_GENERATED = "AI_GENERATED"
    RAG = "RAG"
