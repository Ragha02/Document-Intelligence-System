import json
from pathlib import Path

from PIL import Image

from src.ocr.models import OCRDocument


def load_ocr_document(ocr_path: str | Path) -> OCRDocument:
    path = Path(ocr_path)
    return OCRDocument.model_validate(json.loads(path.read_text(encoding="utf-8")))


def get_page_words_and_boxes(ocr_path: str | Path, page_number: int) -> tuple[list[str], list[list[int]]]:
    document = load_ocr_document(ocr_path)
    page = next(page for page in document.pages if page.page_number == page_number)
    words = [token.text for token in page.words]
    boxes = [token.normalized_bbox for token in page.words]
    return words, boxes


def open_page_image(image_path: str | Path) -> Image.Image:
    return Image.open(image_path).convert("RGB")
