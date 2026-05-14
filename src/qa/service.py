from __future__ import annotations

import re

import torch
from transformers import pipeline

from src.config.settings import get_settings
from src.preprocessing.layoutlmv3 import load_ocr_document
from src.qa.models import QuestionAnswer, QuestionAnswerResult


class DocumentQuestionAnswerer:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.device = 0 if torch.cuda.is_available() else -1
        self.qa_pipeline = None

    def answer(self, document_id: str, question: str) -> QuestionAnswerResult:
        ocr_path = self.settings.ocr_dir / f"{document_id}.json"
        if not ocr_path.exists():
            raise FileNotFoundError(f"OCR artifact not found for document_id={document_id}")

        ocr_document = load_ocr_document(ocr_path)
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        if self.settings.qa_use_hf_model:
            if self.qa_pipeline is None:
                try:
                    self.qa_pipeline = pipeline(
                        "document-question-answering",
                        model=self.settings.qa_model_id,
                        device=self.device,
                    )
                except Exception:
                    self.qa_pipeline = None

        if self.qa_pipeline is not None:
            result = self._answer_with_model(ocr_document, question)
            if result is not None:
                return result

        return self._answer_with_baseline(ocr_document, question)

    def _answer_with_model(self, ocr_document, question: str) -> QuestionAnswerResult | None:
        best_result = None
        best_score = -1.0

        for page in ocr_document.pages[: self.settings.qa_max_pages]:
            if not page.words:
                continue

            word_boxes = [
                (token.text, tuple(token.normalized_bbox))
                for token in page.words
            ]
            predictions = self.qa_pipeline(
                image=page.image_path,
                question=question,
                word_boxes=word_boxes,
                top_k=1,
            )

            if isinstance(predictions, list):
                prediction = predictions[0] if predictions else None
            else:
                prediction = predictions

            if not prediction:
                continue

            score = float(prediction.get("score", 0.0))
            if score <= best_score:
                continue

            best_score = score
            best_result = QuestionAnswerResult(
                document_id=ocr_document.document_id,
                filename=ocr_document.filename,
                question=question,
                engine="impira_layoutlm_document_qa",
                used_model=True,
                answer=QuestionAnswer(
                    answer=str(prediction.get("answer", "")).strip(),
                    confidence=round(score, 4),
                    page_number=page.page_number,
                    start_word_index=prediction.get("start"),
                    end_word_index=prediction.get("end"),
                    source="hf_pipeline",
                ),
            )

        return best_result

    def _answer_with_baseline(self, ocr_document, question: str) -> QuestionAnswerResult:
        lowered = question.lower()
        text = " ".join(word.text for page in ocr_document.pages for word in page.words)

        fallback_answer = ""
        source = "heuristic:preview"

        patterns = [
            ("invoice number", r"(?:invoice|inv)\s*(?:number|no|#)?\s*[:#-]?\s*([A-Z0-9-]{4,})"),
            ("invoice date", r"(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}-\d{2}-\d{4})"),
            ("date", r"(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}-\d{2}-\d{4})"),
            ("total", r"(?:total due|amount due|grand total|total)\s*[:#-]?\s*(\$?\s?[0-9][0-9,]*(?:\.[0-9]{2})?)"),
            ("tax", r"(?:tax|vat|gst)\s*[:#-]?\s*(\$?\s?[0-9][0-9,]*(?:\.[0-9]{2})?)"),
        ]

        for keyword, pattern in patterns:
            if keyword in lowered:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if match:
                    fallback_answer = match.group(1).replace(" ", "").strip()
                    source = f"regex:{keyword}"
                    break

        if not fallback_answer:
            fallback_answer = ocr_document.text_preview.strip() or "No answer found."

        return QuestionAnswerResult(
            document_id=ocr_document.document_id,
            filename=ocr_document.filename,
            question=question,
            engine="qa_regex_baseline",
            used_model=False,
            answer=QuestionAnswer(
                answer=fallback_answer,
                confidence=0.55 if fallback_answer != "No answer found." else 0.0,
                source=source,
            ),
        )
