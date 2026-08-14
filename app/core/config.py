from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"


    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    embedding_dimension: int = 768

    # Duplicate detection
    duplicate_similarity_threshold: float = 0.90
    max_regeneration_attempts: int = 3

    # Concept mastery (concept-driven adaptive learning)
    concept_mastery_min_attempts: int = 3
    concept_mastery_accuracy_threshold: float = 70.0

    # RAG
    chunk_size: int = 800
    chunk_overlap: int = 100
    rag_top_k: int = 4

    # CORS
    allowed_origins: str = "http://localhost:8080"

    # App
    app_env: str = "development"
    log_level: str = "INFO"

    # Internal API key used to authenticate the Spring Boot backend (required)
    internal_api_key: str

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
