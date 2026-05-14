from fastapi import UploadFile

from src.classification.service import DocumentClassifier
from src.extraction.service import DocumentExtractor
from src.ingestion.service import save_uploaded_pdf
from src.ocr.service import process_document_for_ocr
from src.pipeline.models import UnifiedDocumentResponse
from src.preprocessing.layoutlmv3 import load_ocr_document
from src.qa.service import DocumentQuestionAnswerer
from src.schemas.document import UploadResponse


class DocumentPipeline:
    def __init__(self) -> None:
        self.classifier = DocumentClassifier()
        self.extractor = DocumentExtractor()
        self.question_answerer = DocumentQuestionAnswerer()

    async def ingest_and_run(
        self,
        file: UploadFile,
        question: str | None = None,
    ) -> UnifiedDocumentResponse:
        saved_document = await save_uploaded_pdf(file)
        ocr_document = process_document_for_ocr(
            document_id=saved_document.document_id,
            filename=saved_document.filename,
            pdf_path=saved_document.storage_path,
        )

        upload_response = UploadResponse(
            document_id=saved_document.document_id,
            filename=saved_document.filename,
            content_type=saved_document.content_type,
            size_bytes=saved_document.size_bytes,
            storage_path=saved_document.storage_path,
            status="processed",
            message="PDF stored and OCR output generated successfully.",
            page_count=ocr_document.page_count,
            ocr_engine=ocr_document.ocr_engine,
            ocr_output_path=ocr_document.output_path,
            pages=ocr_document.pages,
            text_preview=ocr_document.text_preview,
        )

        classification = self.classifier.classify(saved_document.document_id)
        extraction = self.extractor.extract(saved_document.document_id)
        qa = None
        if question:
            qa = self.question_answerer.answer(saved_document.document_id, question)

        return UnifiedDocumentResponse(
            document=upload_response,
            classification=classification,
            extraction=extraction,
            qa=qa,
        )

    def run_existing(self, document_id: str, question: str | None = None) -> UnifiedDocumentResponse:
        classification = self.classifier.classify(document_id)
        extraction = self.extractor.extract(document_id)
        qa = None
        if question:
            qa = self.question_answerer.answer(document_id, question)

        # Reuse upload-shaped OCR artifact as the document envelope.
        ocr_document = load_ocr_document(
            self.classifier.settings.ocr_dir / f"{document_id}.json"
        )
        upload_response = UploadResponse(
            document_id=ocr_document.document_id,
            filename=ocr_document.filename,
            content_type="application/pdf",
            size_bytes=0,
            storage_path="",
            status="processed",
            message="Document pipeline results assembled from stored OCR artifact.",
            page_count=ocr_document.page_count,
            ocr_engine=ocr_document.ocr_engine,
            ocr_output_path=ocr_document.output_path,
            pages=ocr_document.pages,
            text_preview=ocr_document.text_preview,
        )

        return UnifiedDocumentResponse(
            document=upload_response,
            classification=classification,
            extraction=extraction,
            qa=qa,
        )
