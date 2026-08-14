# ---- IntellectAI AI Learning Service ----
# FastAPI microservice for AI-based quiz generation, RAG over PDFs,
# semantic duplicate detection, and adaptive question difficulty.

FROM python:3.11-slim

# Python environment tuning
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System dependencies:
#  - build-essential: compile some wheels (e.g. PyMuPDF/sentence-transformers deps)
#  - libgomp1: OpenMP runtime needed by PyTorch (sentence-transformers)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Working directory inside the container
WORKDIR /app

# Install Python dependencies first (better layer caching when code changes)
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy the application source code
COPY app/ ./app/

# Default port for uvicorn
EXPOSE 8000

# Run the FastAPI application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
