import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import practice, session, upload
from app.core.config import get_settings
from app.core.exceptions import AppException
from app.core.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

settings = get_settings()

app = FastAPI(
    title="IntellectAI - AI Learning Service",
    description=(
        "Standalone FastAPI microservice powering IntellectAI's AI-based quiz generation, "
        "RAG over uploaded study material, semantic duplicate detection, and adaptive "
        "question difficulty. Consumed by the Spring Boot backend over HTTP."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    logger.warning("AppException on %s %s: %s", request.method, request.url.path, exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


@app.get("/health", tags=["health"])
def health_check() -> dict:
    return {"status": "ok", "service": "intellectai-ai-service"}


app.include_router(practice.router)
app.include_router(upload.router)
app.include_router(session.router)
