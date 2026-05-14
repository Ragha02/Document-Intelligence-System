from pydantic import BaseModel

from src.classification.models import ClassificationResult
from src.extraction.models import ExtractionResult
from src.qa.models import QuestionAnswerResult
from src.schemas.document import UploadResponse


class PipelineQuestionRequest(BaseModel):
    question: str


class PipelineRunRequest(BaseModel):
    question: str | None = None


class UnifiedDocumentResponse(BaseModel):
    document: UploadResponse
    classification: ClassificationResult
    extraction: ExtractionResult
    qa: QuestionAnswerResult | None = None
