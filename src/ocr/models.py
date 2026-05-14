from pydantic import BaseModel, Field


class OCRToken(BaseModel):
    text: str
    confidence: float | None = None
    bbox: list[int] = Field(
        description="Absolute pixel bounding box in [x0, y0, x1, y1] format."
    )
    normalized_bbox: list[int] = Field(
        description="Bounding box normalized to LayoutLM's 0-1000 coordinate space."
    )


class OCRPage(BaseModel):
    page_number: int
    width: int
    height: int
    image_path: str
    words: list[OCRToken]
    source: str


class OCRDocument(BaseModel):
    document_id: str
    filename: str
    page_count: int
    pages: list[OCRPage]
    ocr_engine: str
    output_path: str
    text_preview: str
