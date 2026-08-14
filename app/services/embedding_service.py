"""
Embedding service using Sentence Transformers.

Provides helper functions for generating embeddings for semantic search,
duplicate detection and RAG retrieval.

Model:
    BAAI/bge-base-en-v1.5
Dimension:
    768
"""

import logging

from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

logger.info("Loading embedding model...")

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

logger.info("Embedding model loaded successfully.")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def embed_text(
    text: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[float]:
    """
    Generate an embedding for a single text.

    task_type is ignored because SentenceTransformers does not
    require different task types.
    """

    logger.info(
        "Generating embedding (chars=%d)",
        len(text),
    )

    embedding = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    logger.info(
        "Embedding generated (%d dimensions)",
        len(embedding),
    )

    return embedding.tolist()


def embed_batch(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """
    Generate embeddings for multiple texts.
    """

    logger.info(
        "Generating %d embeddings...",
        len(texts),
    )

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    logger.info(
        "Generated %d embeddings.",
        len(embeddings),
    )

    return embeddings.tolist()