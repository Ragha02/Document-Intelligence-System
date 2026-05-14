from pydantic import BaseModel


class ExtractedField(BaseModel):
    name: str
    value: str
    confidence: float
    page_number: int | None = None
    source: str


class ExtractionResult(BaseModel):
    document_id: str
    filename: str
    document_type_hint: str
    engine: str
    used_checkpoint: bool
    output_path: str
    fields: list[ExtractedField]
    key_values: dict[str, str]
