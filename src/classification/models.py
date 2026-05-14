from pydantic import BaseModel


class ClassificationCandidate(BaseModel):
    label: str
    confidence: float


class PageClassification(BaseModel):
    page_number: int
    label: str
    confidence: float


class ClassificationResult(BaseModel):
    document_id: str
    filename: str
    label: str
    confidence: float
    engine: str
    used_checkpoint: bool
    top_candidates: list[ClassificationCandidate]
    pages: list[PageClassification]
