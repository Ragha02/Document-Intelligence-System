import json
import shutil
from pathlib import Path

import fitz
import pytesseract
from PIL import Image
from pytesseract import TesseractNotFoundError

from src.config.settings import get_settings
from src.ocr.models import OCRDocument, OCRPage, OCRToken


def process_document_for_ocr(document_id: str, filename: str, pdf_path: str) -> OCRDocument:
    settings = get_settings()
    pdf_file = Path(pdf_path)
    render_dir = settings.render_dir / document_id
    render_dir.mkdir(parents=True, exist_ok=True)

    pages, ocr_engine = _extract_pages(pdf_file, render_dir, settings.ocr_dpi)
    ocr_document = OCRDocument(
        document_id=document_id,
        filename=filename,
        page_count=len(pages),
        pages=pages,
        ocr_engine=ocr_engine,
        output_path=str(settings.ocr_dir / f"{document_id}.json"),
        text_preview=_build_text_preview(pages),
    )

    Path(ocr_document.output_path).write_text(
        json.dumps(ocr_document.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return ocr_document


def _extract_pages(pdf_path: Path, render_dir: Path, dpi: int) -> tuple[list[OCRPage], str]:
    document = fitz.open(pdf_path)
    pages: list[OCRPage] = []
    ocr_engine = "pdf_text_layer"

    try:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            image_path = render_dir / f"page-{page_index + 1:03d}.png"
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            pixmap.save(image_path)

            words = _extract_words_from_pdf_page(page)
            page_source = "pdf_text_layer"

            if not words:
                words = _extract_words_with_tesseract(image_path)
                page_source = "tesseract_ocr"
                ocr_engine = "tesseract_ocr"

            pages.append(
                OCRPage(
                    page_number=page_index + 1,
                    width=pixmap.width,
                    height=pixmap.height,
                    image_path=str(image_path),
                    words=words,
                    source=page_source,
                )
            )
    finally:
        document.close()

    return pages, ocr_engine


def _extract_words_from_pdf_page(page: fitz.Page) -> list[OCRToken]:
    words: list[OCRToken] = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        cleaned = text.strip()
        if not cleaned:
            continue

        bbox = [int(x0), int(y0), int(x1), int(y1)]
        words.append(
            OCRToken(
                text=cleaned,
                confidence=None,
                bbox=bbox,
                normalized_bbox=_normalize_bbox(
                    bbox=bbox,
                    width=int(page.rect.width),
                    height=int(page.rect.height),
                ),
            )
        )
    return words


def _extract_words_with_tesseract(image_path: Path) -> list[OCRToken]:
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "No OCR text layer found and Tesseract is unavailable. Install the `tesseract` binary to process scanned PDFs."
        )

    try:
        with Image.open(image_path) as image:
            ocr_result = pytesseract.image_to_data(
                image,
                output_type=pytesseract.Output.DICT,
            )
            width, height = image.size
    except TesseractNotFoundError as exc:
        raise RuntimeError(
            "pytesseract is installed, but the `tesseract` binary is missing from PATH."
        ) from exc

    words: list[OCRToken] = []
    for index, text in enumerate(ocr_result["text"]):
        cleaned = text.strip()
        if not cleaned:
            continue

        left = int(ocr_result["left"][index])
        top = int(ocr_result["top"][index])
        word_width = int(ocr_result["width"][index])
        word_height = int(ocr_result["height"][index])
        confidence = _parse_confidence(ocr_result["conf"][index])
        bbox = [left, top, left + word_width, top + word_height]

        words.append(
            OCRToken(
                text=cleaned,
                confidence=confidence,
                bbox=bbox,
                normalized_bbox=_normalize_bbox(bbox=bbox, width=width, height=height),
            )
        )
    return words


def _normalize_bbox(bbox: list[int], width: int, height: int) -> list[int]:
    if width <= 0 or height <= 0:
        return [0, 0, 0, 0]

    x0, y0, x1, y1 = bbox
    return [
        max(0, min(1000, int(1000 * x0 / width))),
        max(0, min(1000, int(1000 * y0 / height))),
        max(0, min(1000, int(1000 * x1 / width))),
        max(0, min(1000, int(1000 * y1 / height))),
    ]


def _build_text_preview(pages: list[OCRPage], limit: int = 400) -> str:
    text = " ".join(word.text for page in pages for word in page.words)
    return text[:limit]


def _parse_confidence(raw_confidence: str) -> float | None:
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        return None

    if confidence < 0:
        return None
    return round(confidence / 100, 4)
