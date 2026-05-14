from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoProcessor

from src.classification.constants import RVL_CDIP_LABELS
from src.classification.models import (
    ClassificationCandidate,
    ClassificationResult,
    PageClassification,
)
from src.config.settings import get_settings
from src.preprocessing.layoutlmv3 import load_ocr_document, open_page_image


class DocumentClassifier:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.labels = RVL_CDIP_LABELS
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint_path = self.settings.classifier_checkpoint_dir
        self.processor = None
        self.model = None

    def classify(self, document_id: str) -> ClassificationResult:
        ocr_path = self.settings.ocr_dir / f"{document_id}.json"
        if not ocr_path.exists():
            raise FileNotFoundError(f"OCR artifact not found for document_id={document_id}")

        ocr_document = load_ocr_document(ocr_path)

        if self.checkpoint_path.exists():
            return self._classify_with_hugging_face(ocr_document)
        return self._classify_with_baseline(ocr_document)

    def _classify_with_hugging_face(self, ocr_document) -> ClassificationResult:
        if self.processor is None or self.model is None:
            self.processor = AutoProcessor.from_pretrained(
                str(self.checkpoint_path),
                apply_ocr=False,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.checkpoint_path)
            ).to(self.device)
            self.model.eval()

        page_probabilities: list[torch.Tensor] = []
        page_predictions: list[PageClassification] = []

        with torch.no_grad():
            for page in ocr_document.pages:
                words = [token.text for token in page.words]
                boxes = [token.normalized_bbox for token in page.words]
                if not words:
                    continue

                with open_page_image(page.image_path) as image:
                    encoding = self.processor(
                        images=image,
                        text=words,
                        boxes=boxes,
                        truncation=True,
                        padding="max_length",
                        max_length=512,
                        return_tensors="pt",
                    )

                inputs = {key: value.to(self.device) for key, value in encoding.items()}
                logits = self.model(**inputs).logits
                probabilities = torch.softmax(logits, dim=-1).squeeze(0).cpu()
                page_probabilities.append(probabilities)

                page_label_id = int(torch.argmax(probabilities).item())
                page_predictions.append(
                    PageClassification(
                        page_number=page.page_number,
                        label=self.labels[page_label_id],
                        confidence=round(float(probabilities[page_label_id]), 4),
                    )
                )

        if not page_probabilities:
            return self._classify_with_baseline(ocr_document)

        document_probabilities = torch.stack(page_probabilities).mean(dim=0)
        return _build_result(
            document_id=ocr_document.document_id,
            filename=ocr_document.filename,
            probabilities=document_probabilities.tolist(),
            labels=self.labels,
            engine="layoutlmv3_rvl_cdip",
            used_checkpoint=True,
            pages=page_predictions,
        )

    def _classify_with_baseline(self, ocr_document) -> ClassificationResult:
        text = ocr_document.text_preview.lower()
        scores = {label: 0.01 for label in self.labels}

        keyword_rules = {
            "invoice": ["invoice", "bill to", "amount due", "total due"],
            "budget": ["budget", "forecast", "variance"],
            "resume": ["experience", "education", "skills"],
            "form": ["application", "date of birth", "signature", "checkbox"],
            "questionnaire": ["questionnaire", "survey", "please answer"],
            "scientific_report": ["abstract", "methodology", "results"],
            "scientific_publication": ["references", "doi", "introduction"],
            "email": ["from:", "to:", "subject:"],
            "memo": ["memo", "internal", "regarding"],
            "letter": ["dear", "sincerely", "regards"],
            "news_article": ["breaking", "reported", "editor"],
            "presentation": ["agenda", "slide", "overview"],
            "advertisement": ["sale", "offer", "discount"],
            "specification": ["requirements", "specification", "revision"],
            "file_folder": ["file", "folder", "record"],
            "handwritten": ["handwritten"],
        }

        for label, keywords in keyword_rules.items():
            for keyword in keywords:
                if keyword in text:
                    scores[label] += 0.25

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        total = sum(score for _, score in ranked)
        probabilities = [scores[label] / total for label in self.labels]
        page_predictions = [
            PageClassification(page_number=page.page_number, label=ranked[0][0], confidence=0.35)
            for page in ocr_document.pages
        ]

        return _build_result(
            document_id=ocr_document.document_id,
            filename=ocr_document.filename,
            probabilities=probabilities,
            labels=self.labels,
            engine="keyword_baseline",
            used_checkpoint=False,
            pages=page_predictions,
        )


def _build_result(
    document_id: str,
    filename: str,
    probabilities: list[float],
    labels: list[str],
    engine: str,
    used_checkpoint: bool,
    pages: list[PageClassification],
) -> ClassificationResult:
    ranked = sorted(zip(labels, probabilities), key=lambda item: item[1], reverse=True)
    top_candidates = [
        ClassificationCandidate(label=label, confidence=round(float(score), 4))
        for label, score in ranked[:3]
    ]

    return ClassificationResult(
        document_id=document_id,
        filename=filename,
        label=top_candidates[0].label,
        confidence=top_candidates[0].confidence,
        engine=engine,
        used_checkpoint=used_checkpoint,
        top_candidates=top_candidates,
        pages=pages,
    )
