from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _build_sample_pdf_bytes() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 50), "Acme Supplies LLC")
    page.insert_text((72, 72), "Invoice Number INV-1001")
    page.insert_text((72, 92), "Invoice Date 2026-05-10")
    page.insert_text((72, 112), "Tax $10.00")
    page.insert_text((72, 132), "Total Due $125.00")
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def test_health_check() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert "X-Process-Time-MS" in response.headers


def test_upload_pdf_runs_ocr() -> None:
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.pdf", _build_sample_pdf_bytes(), "application/pdf")},
    )

    payload = response.json()

    assert response.status_code == 201
    assert payload["filename"] == "sample.pdf"
    assert payload["content_type"] == "application/pdf"
    assert payload["size_bytes"] > 0
    assert payload["status"] == "processed"
    assert payload["page_count"] == 1
    assert payload["ocr_engine"] == "pdf_text_layer"
    assert Path(payload["storage_path"]).exists()
    assert Path(payload["ocr_output_path"]).exists()
    assert payload["pages"][0]["source"] == "pdf_text_layer"
    assert len(payload["pages"][0]["words"]) >= 4
    assert "Invoice" in payload["text_preview"]


def test_upload_rejects_non_pdf() -> None:
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only scanned PDF uploads are supported at this stage."


def test_validation_errors_are_normalized() -> None:
    response = client.post("/api/v1/documents/missing-id/ask", json={})

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request payload."}


def test_classify_document_returns_prediction() -> None:
    upload_response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.pdf", _build_sample_pdf_bytes(), "application/pdf")},
    )
    document_id = upload_response.json()["document_id"]

    response = client.post(f"/api/v1/documents/{document_id}/classify")
    payload = response.json()

    assert response.status_code == 200
    assert payload["document_id"] == document_id
    assert payload["label"]
    assert payload["engine"] in {"keyword_baseline", "layoutlmv3_rvl_cdip"}
    assert len(payload["top_candidates"]) == 3


def test_extract_document_returns_key_values() -> None:
    upload_response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.pdf", _build_sample_pdf_bytes(), "application/pdf")},
    )
    document_id = upload_response.json()["document_id"]

    response = client.post(f"/api/v1/documents/{document_id}/extract")
    payload = response.json()

    assert response.status_code == 200
    assert payload["document_id"] == document_id
    assert payload["engine"] == "cord_v2_baseline"
    assert payload["key_values"]["invoice_number"] == "INV-1001"
    assert payload["key_values"]["invoice_date"] == "2026-05-10"
    assert payload["key_values"]["total_amount"] == "$125.00"
    assert payload["key_values"]["tax_amount"] == "$10.00"


def test_ask_document_question_returns_answer() -> None:
    upload_response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.pdf", _build_sample_pdf_bytes(), "application/pdf")},
    )
    document_id = upload_response.json()["document_id"]

    response = client.post(
        f"/api/v1/documents/{document_id}/ask",
        json={"question": "What is the total due?"},
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["document_id"] == document_id
    assert payload["question"] == "What is the total due?"
    assert payload["answer"]["answer"] == "$125.00"
    assert payload["engine"] in {"qa_regex_baseline", "impira_layoutlm_document_qa"}


def test_process_document_runs_unified_pipeline() -> None:
    response = client.post(
        "/api/v1/documents/process",
        files={"file": ("sample.pdf", _build_sample_pdf_bytes(), "application/pdf")},
        params={"question": "What is the total due?"},
    )
    payload = response.json()

    assert response.status_code == 201
    assert payload["document"]["filename"] == "sample.pdf"
    assert payload["classification"]["document_id"] == payload["document"]["document_id"]
    assert payload["extraction"]["key_values"]["invoice_number"] == "INV-1001"
    assert payload["qa"]["answer"]["answer"] == "$125.00"


def test_process_existing_document_runs_unified_pipeline() -> None:
    upload_response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.pdf", _build_sample_pdf_bytes(), "application/pdf")},
    )
    document_id = upload_response.json()["document_id"]

    response = client.post(
        f"/api/v1/documents/{document_id}/process",
        json={"question": "What is the invoice number?"},
    )
    payload = response.json()

    assert response.status_code == 200
    assert payload["document"]["document_id"] == document_id
    assert payload["classification"]["document_id"] == document_id
    assert payload["extraction"]["document_id"] == document_id
    assert payload["qa"]["answer"]["answer"] == "INV-1001"
