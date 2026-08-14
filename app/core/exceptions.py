class AppException(Exception):
    """Base application exception -> mapped to an HTTP response by main.py."""

    status_code = 500
    detail = "Internal server error"

    def __init__(self, detail: str | None = None):
        if detail:
            self.detail = detail
        super().__init__(self.detail)


class SessionNotFoundError(AppException):
    status_code = 404
    detail = "Practice session not found"


class InvalidDifficultyStateError(AppException):
    status_code = 400
    detail = "Invalid difficulty/session state"


class QuestionGenerationError(AppException):
    status_code = 502
    detail = "Failed to generate a question from the AI provider"


class NoQuestionAvailableError(AppException):
    status_code = 400
    detail = "No active question for this session. Call /practice/question first."


class DocumentProcessingError(AppException):
    status_code = 422
    detail = "Failed to process the uploaded document"


class NoDocumentContextError(AppException):
    status_code = 404
    detail = "No relevant document context found for this session/topic. Upload material first."


class RoadmapGenerationError(AppException):
    status_code = 502
    detail = "Failed to generate a learning roadmap from the AI provider"


class TopicCompletedError(AppException):
    status_code = 400
    detail = "All concepts for this topic have already been mastered at every difficulty level"
