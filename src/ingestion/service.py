from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from src.config.settings import get_settings


@dataclass
class SavedDocument:
    document_id: str
    filename: str
    content_type: str
    size_bytes: int
    storage_path: str


async def save_uploaded_pdf(file: UploadFile) -> SavedDocument:
    settings = get_settings()
    document_id = uuid4().hex
    extension = Path(file.filename or "document.pdf").suffix or ".pdf"
    stored_name = f"{document_id}{extension.lower()}"
    destination = settings.upload_dir / stored_name

    content = await file.read()
    destination.write_bytes(content)

    return SavedDocument(
        document_id=document_id,
        filename=file.filename or stored_name,
        content_type=file.content_type or "application/pdf",
        size_bytes=len(content),
        storage_path=str(destination),
    )
