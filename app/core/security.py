import secrets

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_internal_key(x_internal_api_key: str = Header(...)) -> None:
    """FastAPI dependency that ensures the caller provides the expected
    X-Internal-Api-Key header. Raises HTTP 403 when missing/invalid.
    Uses secrets.compare_digest() to avoid timing attacks.
    """
    settings = get_settings()
    expected = settings.internal_api_key
    # Prevent accidental None comparisons and use constant-time comparison
    if not expected or not secrets.compare_digest(x_internal_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing internal API key",
        )
