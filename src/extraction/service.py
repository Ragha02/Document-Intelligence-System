import json
import re
from pathlib import Path

from src.config.settings import get_settings
from src.extraction.models import ExtractedField, ExtractionResult
from src.preprocessing.layoutlmv3 import load_ocr_document


class DocumentExtractor:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.checkpoint_path = self.settings.extractor_checkpoint_dir

    def extract(self, document_id: str) -> ExtractionResult:
        ocr_path = self.settings.ocr_dir / f"{document_id}.json"
        if not ocr_path.exists():
            raise FileNotFoundError(f"OCR artifact not found for document_id={document_id}")

        ocr_document = load_ocr_document(ocr_path)

        # The API is stable now; the learning-based path can replace the baseline later.
        result = self._extract_with_baseline(ocr_document)
        Path(result.output_path).write_text(
            json.dumps(result.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        return result

    def _extract_with_baseline(self, ocr_document) -> ExtractionResult:
        lines = _build_document_lines(ocr_document)
        text = "\n".join(line["text"] for line in lines)
        fields: list[ExtractedField] = []

        for field_name, labels in _FIELD_LABELS.items():
            label_field = _extract_from_labels(lines, field_name, labels)
            if label_field is not None:
                fields.append(label_field)

        fallback_fields = [
            _extract_invoice_number(text),
            _extract_date(text, "invoice_date"),
            _extract_money(text, "total_amount", ["total due", "amount due", "total"]),
            _extract_money(text, "tax_amount", ["tax", "vat", "gst"]),
        ]
        for field in fallback_fields:
            if field is not None and field.name not in {item.name for item in fields}:
                fields.append(field)

        vendor_name = _extract_vendor_name(lines)
        if vendor_name is not None and vendor_name.name not in {item.name for item in fields}:
            fields.append(vendor_name)

        fields = _dedupe_fields(fields)
        key_values = {field.name: field.value for field in fields}

        return ExtractionResult(
            document_id=ocr_document.document_id,
            filename=ocr_document.filename,
            document_type_hint="invoice_or_receipt",
            engine="cord_v2_baseline",
            used_checkpoint=False,
            output_path=str(self.settings.extraction_dir / f"{ocr_document.document_id}.json"),
            fields=fields,
            key_values=key_values,
        )


_FIELD_LABELS = {
    "invoice_number": ["invoice number", "invoice no", "invoice #", "inv no", "inv #"],
    "invoice_date": ["invoice date", "date"],
    "vendor_name": ["vendor", "seller", "supplier", "from"],
    "total_amount": ["total due", "amount due", "grand total", "total"],
    "tax_amount": ["tax", "vat", "gst"],
}


def _build_document_lines(ocr_document) -> list[dict]:
    lines: list[dict] = []
    for page in ocr_document.pages:
        page_tokens = sorted(page.words, key=lambda word: (word.bbox[1], word.bbox[0]))
        grouped: list[dict] = []
        for token in page_tokens:
            y_mid = (token.bbox[1] + token.bbox[3]) / 2
            placed = False
            for line in grouped:
                if abs(line["y_mid"] - y_mid) <= 14:
                    line["tokens"].append(token)
                    line["y_mid"] = (line["y_mid"] + y_mid) / 2
                    placed = True
                    break
            if not placed:
                grouped.append({"page_number": page.page_number, "y_mid": y_mid, "tokens": [token]})

        for line in grouped:
            sorted_tokens = sorted(line["tokens"], key=lambda word: word.bbox[0])
            line_text = " ".join(token.text for token in sorted_tokens).strip()
            if not line_text:
                continue
            lines.append(
                {
                    "page_number": line["page_number"],
                    "text": line_text,
                    "tokens": sorted_tokens,
                    "y_mid": line["y_mid"],
                }
            )
    return lines


def _extract_from_labels(lines: list[dict], field_name: str, labels: list[str]) -> ExtractedField | None:
    for line in lines:
        lower_text = line["text"].lower()
        for label in labels:
            if label not in lower_text:
                continue
            value = _value_after_label(line["text"], label)
            if value:
                return ExtractedField(
                    name=field_name,
                    value=value,
                    confidence=0.9,
                    page_number=line["page_number"],
                    source=f"label_match:{label}",
                )
    return None


def _value_after_label(text: str, label: str) -> str:
    pattern = re.compile(rf"{re.escape(label)}\s*[:#-]?\s*(.+)$", re.IGNORECASE)
    match = pattern.search(text)
    if not match:
        return ""
    return match.group(1).strip()


def _extract_invoice_number(text: str) -> ExtractedField | None:
    match = re.search(
        r"(?:invoice|inv)\s*(?:number|no|#)?\s*[:#-]?\s*([A-Z0-9-]{4,})",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    return ExtractedField(
        name="invoice_number",
        value=match.group(1).strip(),
        confidence=0.76,
        source="regex:invoice_number",
    )


def _extract_date(text: str, field_name: str) -> ExtractedField | None:
    match = re.search(r"(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}-\d{2}-\d{4})", text)
    if match is None:
        return None
    return ExtractedField(
        name=field_name,
        value=match.group(1).strip(),
        confidence=0.72,
        source="regex:date",
    )


def _extract_money(text: str, field_name: str, labels: list[str]) -> ExtractedField | None:
    for label in labels:
        pattern = re.compile(
            rf"{re.escape(label)}\s*[:#-]?\s*(\$?\s?[0-9][0-9,]*(?:\.[0-9]{{2}})?)",
            re.IGNORECASE,
        )
        match = pattern.search(text)
        if match:
            return ExtractedField(
                name=field_name,
                value=match.group(1).replace(" ", "").strip(),
                confidence=0.82,
                source=f"regex:{field_name}",
            )
    return None


def _extract_vendor_name(lines: list[dict]) -> ExtractedField | None:
    ignored_terms = {
        "invoice",
        "bill to",
        "ship to",
        "date",
        "total",
        "tax",
        "amount due",
        "invoice number",
    }

    for line in lines[:6]:
        text = line["text"].strip()
        lowered = text.lower()
        if any(term in lowered for term in ignored_terms):
            continue
        if sum(character.isdigit() for character in text) > 4:
            continue
        if len(text.split()) < 2:
            continue
        if len(text) > 60:
            continue
        return ExtractedField(
            name="vendor_name",
            value=text,
            confidence=0.55,
            page_number=line["page_number"],
            source="heuristic:header_line",
        )
    return None


def _dedupe_fields(fields: list[ExtractedField]) -> list[ExtractedField]:
    deduped: dict[str, ExtractedField] = {}
    for field in fields:
        existing = deduped.get(field.name)
        if existing is None or field.confidence > existing.confidence:
            deduped[field.name] = field
    return list(deduped.values())
