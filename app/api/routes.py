from fastapi import APIRouter, File, HTTPException, UploadFile, status

from src.classification.models import ClassificationResult
from src.classification.service import DocumentClassifier
from src.extraction.models import ExtractionResult
from src.extraction.service import DocumentExtractor
from src.ingestion.service import save_uploaded_pdf
from src.ocr.service import process_document_for_ocr
from src.pipeline.models import PipelineRunRequest, UnifiedDocumentResponse
from src.pipeline.service import DocumentPipeline
from src.qa.models import QuestionAnswerResult, QuestionRequest
from src.qa.service import DocumentQuestionAnswerer
from src.schemas.document import HealthResponse, UploadResponse

router = APIRouter()
classifier = DocumentClassifier()
extractor = DocumentExtractor()
question_answerer = DocumentQuestionAnswerer()
document_pipeline = DocumentPipeline()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if file.content_type not in {"application/pdf", "application/x-pdf"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only scanned PDF uploads are supported at this stage.",
        )

    saved_document = await save_uploaded_pdf(file)
    try:
        ocr_document = process_document_for_ocr(
            document_id=saved_document.document_id,
            filename=saved_document.filename,
            pdf_path=saved_document.storage_path,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return UploadResponse(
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


@router.post(
    "/documents/{document_id}/classify",
    response_model=ClassificationResult,
    tags=["documents"],
)
async def classify_document(document_id: str) -> ClassificationResult:
    try:
        return classifier.classify(document_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/documents/{document_id}/extract",
    response_model=ExtractionResult,
    tags=["documents"],
)
async def extract_document_fields(document_id: str) -> ExtractionResult:
    try:
        return extractor.extract(document_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/documents/{document_id}/ask",
    response_model=QuestionAnswerResult,
    tags=["documents"],
)
async def ask_document_question(document_id: str, payload: QuestionRequest) -> QuestionAnswerResult:
    try:
        return question_answerer.answer(document_id=document_id, question=payload.question)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/documents/process",
    response_model=UnifiedDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def process_document(
    file: UploadFile = File(...),
    question: str | None = None,
) -> UnifiedDocumentResponse:
    if file.content_type not in {"application/pdf", "application/x-pdf"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only scanned PDF uploads are supported at this stage.",
        )

    try:
        return await document_pipeline.ingest_and_run(file=file, question=question)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/documents/{document_id}/process",
    response_model=UnifiedDocumentResponse,
    tags=["documents"],
)
async def process_existing_document(
    document_id: str,
    payload: PipelineRunRequest,
) -> UnifiedDocumentResponse:
    try:
        return document_pipeline.run_existing(document_id=document_id, question=payload.question)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
