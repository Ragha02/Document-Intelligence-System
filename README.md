# Document Intelligence Pipeline

An end-to-end document AI system for scanned PDFs. Upload invoices, receipts, forms, or contracts to:

- preserve layout-aware OCR output
- classify the document type
- extract key-value pairs
- answer natural-language questions
- inspect everything through both API endpoints and a Gradio demo

## What This Project Does

This repository turns scanned or text-backed PDF documents into structured machine-readable outputs.

Current capabilities:

- PDF ingestion and page rendering
- OCR with bounding boxes and normalized LayoutLM-style coordinates
- document classification
- invoice and receipt-style field extraction
- document question answering
- unified orchestration endpoint for one-call processing
- Gradio demo UI for upload, preview, extraction, and Q&A

The implementation is designed as a practical MVP first:

- broad document classification is modeled after RVL-CDIP
- extraction is currently strongest for invoice and receipt-style layouts
- QA defaults to a fast local baseline, with Hugging Face document QA available as an opt-in path

## Why It Exists

Many real-world document workflows need more than plain OCR. They need structure:

- what type of document is this?
- where is the invoice number?
- what is the total due?
- who is the vendor?
- can a user ask questions without reading the full PDF manually?

This project packages those capabilities into one developer-friendly system.

## Core Features

- **OCR + layout preservation**
  Uses PyMuPDF page rendering and OCR-aware token storage with word boxes and normalized coordinates.

- **Document classification**
  Supports a LayoutLMv3-compatible classification path and a working baseline fallback.

- **Structured extraction**
  Extracts invoice and receipt-style fields such as invoice number, invoice date, vendor name, tax, and total amount.

- **Document Q&A**
  Answers natural-language questions over processed documents.

- **Unified pipeline**
  A single endpoint can ingest a document and return OCR, classification, extraction, and optional QA in one response.

- **Interactive demo**
  A Gradio app gives a non-technical interface for upload, preview, structured extraction, and follow-up questions.

## Architecture

```text
PDF Upload
   |
   v
PDF Storage -> Page Rendering -> OCR Tokens + Boxes -> OCR Artifact JSON
                                                  |-> Classification
                                                  |-> Extraction
                                                  |-> Question Answering
                                                  v
                                       Unified JSON Response
                                                  |
                                                  v
                                           API + Gradio UI
```

## Repository Layout

```text
.
├── app/                    # FastAPI app and routes
├── demo/                   # Gradio demo UI
├── data/
│   ├── raw/                # uploads and evaluation samples
│   ├── interim/            # rendered page images
│   └── processed/          # OCR and extraction artifacts
├── models/checkpoints/     # optional fine-tuned checkpoints
├── scripts/                # training, benchmarking, evaluation helpers
├── src/
│   ├── classification/
│   ├── config/
│   ├── extraction/
│   ├── ingestion/
│   ├── ocr/
│   ├── pipeline/
│   ├── preprocessing/
│   ├── qa/
│   ├── schemas/
│   └── utils/
└── tests/
```

## Tech Stack

- Python
- FastAPI
- Gradio
- PyTorch
- Hugging Face `transformers`
- Hugging Face `datasets`
- PyMuPDF
- Tesseract via `pytesseract`

## Models and Datasets Used

### Models

- [`microsoft/layoutlmv3-base`](https://huggingface.co/microsoft/layoutlmv3-base)
  Used as the LayoutLMv3-compatible backbone for document classification and future extraction work.

- [`impira/layoutlm-document-qa`](https://huggingface.co/impira/layoutlm-document-qa)
  Used for the optional document question-answering path.

### Datasets

- [`aharley/rvl_cdip`](https://huggingface.co/datasets/aharley/rvl_cdip)
  Used as the target label space and training direction for document classification.

- [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
  Used as the extraction reference dataset for receipt and invoice-style structured fields.

## Source References

Primary references used while building this project:

- Hugging Face model card: [`microsoft/layoutlmv3-base`](https://huggingface.co/microsoft/layoutlmv3-base)
- Hugging Face model card: [`impira/layoutlm-document-qa`](https://huggingface.co/impira/layoutlm-document-qa)
- Hugging Face dataset card: [`aharley/rvl_cdip`](https://huggingface.co/datasets/aharley/rvl_cdip)
- Hugging Face dataset card: [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
- Hugging Face Transformers docs: [Document Question Answering](https://huggingface.co/docs/transformers/tasks/document_question_answering)
- FastAPI docs: [Handling Errors](https://fastapi.tiangolo.com/tutorial/handling-errors/)
- FastAPI docs: [Middleware](https://fastapi.tiangolo.com/tutorial/middleware/)
- Gradio docs: [Blocks](https://www.gradio.app/docs/gradio/blocks)
- PyMuPDF docs: [OCR and text extraction recipes](https://pymupdf.qubitpi.org/en/latest/recipes-ocr.html)
- PyMuPDF docs: [The Basics](https://pymupdf.readthedocs.io/en/latest/the-basics.html)

## Current API

### Health

- `GET /api/v1/health`

### OCR / ingestion

- `POST /api/v1/documents/upload`

### Classification

- `POST /api/v1/documents/{document_id}/classify`

### Extraction

- `POST /api/v1/documents/{document_id}/extract`

### Question answering

- `POST /api/v1/documents/{document_id}/ask`

### Unified pipeline

- `POST /api/v1/documents/process`
- `POST /api/v1/documents/{document_id}/process`

## Example Unified Response

```json
{
  "document": {
    "document_id": "1234abcd",
    "filename": "invoice.pdf",
    "page_count": 1
  },
  "classification": {
    "label": "invoice",
    "confidence": 0.77
  },
  "extraction": {
    "key_values": {
      "invoice_number": "INV-1001",
      "invoice_date": "2026-05-10",
      "vendor_name": "Acme Supplies LLC",
      "tax_amount": "$10.00",
      "total_amount": "$125.00"
    }
  },
  "qa": {
    "question": "What is the total due?",
    "answer": {
      "answer": "$125.00",
      "confidence": 0.55
    }
  }
}
```

## Local Setup

This project is currently validated on Python `3.13`.

```bash
/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Run the API:

```bash
source .venv/bin/activate
uvicorn app.main:app --reload
```

Run the demo UI:

```bash
source .venv/bin/activate
python demo/app.py
```

## Configuration

Environment variables are documented in [.env.example](.env.example).

Important ones:

- `OCR_DPI`
- `CLASSIFIER_MODEL_ID`
- `CLASSIFIER_CHECKPOINT_DIR`
- `EXTRACTOR_MODEL_ID`
- `EXTRACTOR_CHECKPOINT_DIR`
- `QA_MODEL_ID`
- `QA_MAX_PAGES`
- `QA_USE_HF_MODEL`

## Demo UI

The Gradio demo in [demo/app.py](demo/app.py) supports:

- PDF upload
- full pipeline processing
- rendered page preview
- structured JSON inspection
- follow-up Q&A against the processed document

The UI is backed by the same orchestration layer as the API.

## Evaluation and Hardening

Phase 8 added the operational pieces needed to move beyond a prototype:

- request logging middleware
- normalized validation and internal error responses
- response timing via `X-Process-Time-MS`
- benchmark script
- local evaluation script
- sample evaluation-set layout under `data/raw/samples/`

### Benchmark

Benchmark a single PDF:

```bash
source .venv/bin/activate
python scripts/benchmark_pipeline.py path/to/document.pdf --runs 3 --question "What is the total due?"
```

### Evaluate Local Samples

Create sample folders as documented in [data/raw/samples/README.md](data/raw/samples/README.md), then run:

```bash
source .venv/bin/activate
python scripts/evaluate_pipeline.py --samples-dir data/raw/samples
```

### Tests

```bash
source .venv/bin/activate
pytest
```

Current status:

- API routes verified with automated tests
- unified pipeline verified
- Gradio demo import and callback path smoke-tested

## Design Notes

- OCR is the foundation of the whole system. Classification, extraction, and QA all depend on reliable word boxes.
- The current extraction layer is intentionally optimized for invoice and receipt-like layouts.
- LayoutLMv3 and document QA model integration paths are present, but some production-grade model use remains opt-in or checkpoint-dependent.
- Multi-page aggregation works, but the project still behaves most strongly on shorter invoice-like documents.

## Limitations

- Contracts and generic forms are not yet deeply supervised for extraction.
- The default QA path favors responsiveness over maximum model quality by using a baseline first.
- Fine-tuned checkpoints for classification and extraction are optional and not bundled in the repository.
- Accuracy on noisy, skewed, or very low-resolution scans will vary with OCR quality.

## Roadmap

- stronger extraction training on `cord-v2`-style supervision
- better contract and form extraction coverage
- richer QA span grounding back to page regions
- deployment packaging and environment profiles
- sample evaluation corpus with reproducible metrics

## Verification Snapshot

At the current state of the repository:

- `pytest` passes
- the unified pipeline returns OCR, classification, extraction, and QA together
- the Gradio app builds and runs against the same backend logic

## License and Usage

Before distributing a production version, review the licenses and usage terms of:

- the Hugging Face models and datasets above
- Tesseract language data
- any additional checkpoints or sample documents you add

This is especially important if you plan to commercialize the project or bundle trained checkpoints.
