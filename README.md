# IntellectAI — AI Learning Service

Standalone FastAPI microservice that powers IntellectAI's AI-driven
quizzing: concept-by-concept adaptive question generation, RAG over
uploaded study material, semantic duplicate detection, and mastery-based
difficulty progression. It's consumed exclusively by the
[Spring Boot backend](https://github.com/xpnsn/intellect-ai) over HTTP —
it has no UI and no end-user auth of its own.

## What it does

Rather than firing off an isolated LLM prompt per question, this service
treats each topic as an ordered **roadmap of concepts** and walks a
learner through it:

1. **Roadmap generation** — the first time a topic is requested, Gemini
   breaks it down into an ordered list of concepts to master. The roadmap
   is generated once and reused for every future session on that topic.
2. **Concept-targeted question generation** — every question is generated
   for a specific concept the application chose, not one Gemini picks
   itself. Questions can come purely from the model's own knowledge
   (`/practice/question`) or be grounded strictly in a document the user
   uploaded (`/practice/rag`).
3. **Mastery tracking** — each answer updates attempt/accuracy stats for
   the current concept *at the current difficulty*. Once a concept is
   mastered, the session advances to the next one.
4. **Difficulty escalation** — once every concept in the roadmap is
   mastered at a difficulty, the session escalates (`EASY → MEDIUM →
   HARD`) and loops back through the same roadmap with harder questions,
   rather than a simple streak-based "3 right = harder" heuristic.
5. **Duplicate avoidance** — generated questions are embedded and checked
   against previously-asked questions in the session via a vector
   similarity search, regenerating on a near-duplicate.

## Architecture

```
app/
├── main.py                  FastAPI app, CORS, global error handling
├── api/
│   ├── practice.py          /practice/start, /question, /rag, /evaluate
│   ├── session.py           /session (get/list/delete)
│   └── upload.py            /upload (PDF ingestion for RAG)
├── core/
│   ├── config.py            Settings (env-driven)
│   ├── security.py          Internal API key check (Spring Boot ⇄ service)
│   ├── exceptions.py        Domain exceptions → HTTP status mapping
│   └── logging_config.py
├── models/
│   └── session_store.py     In-memory session state
├── services/
│   ├── concept_service.py   Roadmap generation/lookup, mastery, progression
│   ├── gemini_service.py    All Gemini prompts/calls (questions + roadmaps)
│   ├── rag_service.py       Context retrieval for grounded questions
│   ├── pdf_service.py       PDF parsing/chunking
│   ├── embedding_service.py Sentence-transformer embeddings
│   └── duplicate_service.py Semantic duplicate detection
├── schemas/                 Pydantic request/response models
└── vectorstore/
    └── qdrant.py             Qdrant client wrapper
```

**Roadmap and mastery decisions live entirely in `concept_service.py`.**
Gemini is only ever asked to (a) produce a roadmap once, or (b) write a
question for the concept the application tells it to — it never picks
which concept to test.

## Tech stack

- **FastAPI** + **Pydantic v2** / **pydantic-settings**
- **Google Gemini** (`google-genai`) for question and roadmap generation
- **Qdrant** for vector storage (duplicate detection + RAG retrieval)
- **sentence-transformers** for embeddings
- **PyMuPDF** for PDF parsing

## Getting started

### Prerequisites

- Python 3.12
- A running [Qdrant](https://qdrant.tech/) instance (local via Docker, or
  Qdrant Cloud)
- A Gemini API key

### Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then fill in the values below
uvicorn app.main:app --reload --port 8000
```

Interactive API docs are then available at `http://localhost:8000/docs`.

### Configuration

All settings are read from environment variables / `.env`:

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | yes | — | Google Gemini API key |
| `GEMINI_MODEL` | no | `gemini-3.1-flash-lite` | Model used for questions and roadmaps |
| `QDRANT_URL` | no | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_API_KEY` | no | — | Only needed for Qdrant Cloud |
| `EMBEDDING_DIMENSION` | no | `768` | Must match the embedding model's output size |
| `DUPLICATE_SIMILARITY_THRESHOLD` | no | `0.90` | Cosine similarity above which a question is treated as a duplicate |
| `MAX_REGENERATION_ATTEMPTS` | no | `3` | Regeneration attempts before giving up on a duplicate |
| `CONCEPT_MASTERY_MIN_ATTEMPTS` | no | `3` | Minimum attempts before a concept can be marked mastered |
| `CONCEPT_MASTERY_ACCURACY_THRESHOLD` | no | `70.0` | Accuracy % required to master a concept |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | no | `800` / `100` | PDF chunking for RAG indexing |
| `RAG_TOP_K` | no | `4` | Chunks retrieved per RAG question |
| `ALLOWED_ORIGINS` | no | `http://localhost:8080` | Comma-separated CORS origins |
| `INTERNAL_API_KEY` | **yes** | — | Shared secret the Spring Boot backend must send on every request (see below) |

The service will fail to start if `INTERNAL_API_KEY` is unset — there's no
default, by design.

## Security

This service has no user-facing authentication — it trusts exactly one
caller, the Spring Boot backend, which handles all end-user JWT auth
itself. Every request (except `GET /health`) must carry:

```
X-Internal-Api-Key: <value of INTERNAL_API_KEY>
```

Requests without a matching key receive `403 Forbidden`.

## API overview

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/practice/start` | Start a session (generates/reuses the topic's concept roadmap) |
| `POST` | `/practice/question` | Generate the next AI question for the session's current concept |
| `POST` | `/practice/rag` | Generate the next question grounded in uploaded document context |
| `POST` | `/practice/evaluate` | Submit an answer; updates mastery and advances concept/difficulty |
| `POST` | `/upload` | Upload a PDF to ground future `/practice/rag` questions |
| `GET` | `/session/{session_id}` | Full current state of a session |
| `GET` | `/session` | List all sessions |
| `DELETE` | `/session/{session_id}` | Delete a session and its indexed vectors |
| `GET` | `/health` | Liveness check (no auth required) |

Full request/response schemas are in `app/schemas/` and served live at
`/docs`.

## Notes on current limitations

- Session and roadmap state are **in-memory**, which is fine for a single
  worker/instance but won't survive a restart or scale across multiple
  workers. Swapping in a persistent store (e.g. Redis for sessions, a
  small `roadmaps` table for concept roadmaps) is the natural next step
  for production.
- There's no per-user access control here — the Spring Boot backend is
  the trust and ownership boundary; this service only enforces that the
  caller *is* Spring Boot.
