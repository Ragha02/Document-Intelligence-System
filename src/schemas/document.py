from pydantic import BaseModel

from src.ocr.models import OCRPage


class HealthResponse(BaseModel):
    status: str


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    content_type: str
    size_bytes: int
    storage_path: str
    status: str
    message: str
    page_count: int
    ocr_engine: str
    ocr_output_path: str
    pages: list[OCRPage]
    text_preview: str
