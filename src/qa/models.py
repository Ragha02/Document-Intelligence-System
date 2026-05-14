from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str


class QuestionAnswer(BaseModel):
    answer: str
    confidence: float
    page_number: int | None = None
    start_word_index: int | None = None
    end_word_index: int | None = None
    source: str


class QuestionAnswerResult(BaseModel):
    document_id: str
    filename: str
    question: str
    engine: str
    used_model: bool
    answer: QuestionAnswer
