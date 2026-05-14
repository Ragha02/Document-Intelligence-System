<div align="center">

<img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/PyTorch-2.12-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />
<img src="https://img.shields.io/badge/Gradio-5.29-FF7C00?style=for-the-badge&logo=gradio&logoColor=white" />
<img src="https://img.shields.io/badge/LayoutLMv3-Microsoft-0078D4?style=for-the-badge&logo=microsoft&logoColor=white" />

<br /><br />

# 📄 Document Intelligence System

### An end-to-end AI pipeline that transforms scanned PDFs into structured, queryable intelligence.

Upload invoices, receipts, forms, or contracts — and get back OCR tokens, document classification, key-value extraction, and natural-language Q&A through a unified API or an interactive Gradio demo.

<br />

[![License](https://img.shields.io/badge/License-Review%20Before%20Use-yellow?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13+-blue?style=flat-square&logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-teal?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-Pytest-green?style=flat-square&logo=pytest)](./tests/)

</div>

---

## ✨ What This Project Does

This system turns **scanned or text-backed PDF documents** into structured, machine-readable outputs — in a single API call.

| Capability | Description |
|---|---|
| 📥 **PDF Ingestion** | Upload a PDF and render pages to high-DPI images |
| 🔤 **Layout-Aware OCR** | Extract tokens with bounding boxes and LayoutLM-style normalized coordinates |
| 🏷️ **Document Classification** | Identify document type (invoice, form, letter, etc.) via LayoutLMv3 |
| 🔑 **Key-Value Extraction** | Pull structured fields like invoice number, vendor, total, date |
| 💬 **Document Q&A** | Ask natural-language questions directly over a processed document |
| 🔄 **Unified Pipeline** | One endpoint → OCR + classification + extraction + optional Q&A |
| 🖥️ **Gradio Demo UI** | Non-technical interface for upload, preview, extraction, and Q&A |

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
PDF Storage ──► Page Rendering ──► OCR Tokens + Boxes ──► OCR Artifact JSON
                                              │
                                              ├──► Classification  (LayoutLMv3 / baseline)
                                              │
                                              ├──► Extraction      (invoice/receipt fields)
                                              │
                                              └──► Question Answering
                                                          │
                                                          ▼
                                               Unified JSON Response
                                                          │
                                                          ▼
                                              REST API  +  Gradio UI
```

---

## 📂 Repository Layout

```
.
├── app/                    # FastAPI application, routes, and middleware
├── demo/                   # Gradio demo UI
├── data/
│   ├── raw/                # Uploads and evaluation samples
│   ├── interim/            # Rendered page images
│   └── processed/          # OCR and extraction artifact JSON
├── models/
│   └── checkpoints/        # Optional fine-tuned model checkpoints
├── scripts/                # Training, benchmarking, and evaluation helpers
├── src/
│   ├── classification/     # LayoutLMv3 classification service
│   ├── config/             # Pydantic settings and environment loading
│   ├── extraction/         # Key-value extraction service
│   ├── ingestion/          # PDF upload and storage
│   ├── ocr/                # PyMuPDF rendering + pytesseract OCR
│   ├── pipeline/           # Unified orchestration layer
│   ├── preprocessing/      # LayoutLMv3 token/box preprocessing
│   ├── qa/                 # Document question-answering service
│   ├── schemas/            # Pydantic response models
│   └── utils/              # Logging, error handling
└── tests/                  # Pytest API and pipeline tests
```

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology |
|---|---|
| **API Framework** | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) |
| **ML Framework** | ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) |
| **Transformers** | ![HuggingFace](https://img.shields.io/badge/🤗%20Transformers-FFD21E?logoColor=black) |
| **PDF Processing** | ![PyMuPDF](https://img.shields.io/badge/PyMuPDF-009900?logoColor=white) |
| **OCR Engine** | ![Tesseract](https://img.shields.io/badge/Tesseract-4285F4?logo=google&logoColor=white) |
| **Demo UI** | ![Gradio](https://img.shields.io/badge/Gradio-FF7C00?logoColor=white) |
| **Data Validation** | ![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white) |
| **Testing** | ![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?logo=pytest&logoColor=white) |
| **Language** | ![Python](https://img.shields.io/badge/Python%203.13-3776AB?logo=python&logoColor=white) |

</div>

---

## 🤖 Models & Datasets

### Models

| Model | Source | Usage |
|---|---|---|
| `microsoft/layoutlmv3-base` | [🤗 Hugging Face](https://huggingface.co/microsoft/layoutlmv3-base) | Document classification backbone |
| `impira/layoutlm-document-qa` | [🤗 Hugging Face](https://huggingface.co/impira/layoutlm-document-qa) | Document question-answering path |

### Datasets

| Dataset | Source | Usage |
|---|---|---|
| `aharley/rvl_cdip` | [🤗 Hugging Face](https://huggingface.co/datasets/aharley/rvl_cdip) | 16-class document classification label space |
| `naver-clova-ix/cord-v2` | [🤗 Hugging Face](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | Extraction reference for receipt/invoice fields |

---

## 🚀 Local Setup

> **Requirement:** Python `3.13+` validated on macOS.

```bash
# 1. Create and activate a virtual environment
/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
```

**Run the API server:**
```bash
source .venv/bin/activate
uvicorn app.main:app --reload
```

**Run the Gradio demo UI:**
```bash
source .venv/bin/activate
python demo/app.py
```

---

## ⚙️ Configuration

All configuration is managed via environment variables. See [`.env.example`](.env.example) for the full reference.

| Variable | Description |
|---|---|
| `OCR_DPI` | Resolution for page rendering (default: `144`) |
| `CLASSIFIER_MODEL_ID` | HuggingFace model ID for classification |
| `CLASSIFIER_CHECKPOINT_DIR` | Path to fine-tuned classification checkpoint |
| `EXTRACTOR_MODEL_ID` | HuggingFace model ID for extraction |
| `EXTRACTOR_CHECKPOINT_DIR` | Path to fine-tuned extraction checkpoint |
| `QA_MODEL_ID` | HuggingFace model ID for document Q&A |
| `QA_MAX_PAGES` | Maximum pages to process for Q&A |
| `QA_USE_HF_MODEL` | Set `true` to enable the HF Q&A model path |

---

## 🌐 API Reference

Base URL: `http://localhost:8000/api/v1`

### Health
```
GET  /health
```

### Document Ingestion & OCR
```
POST /documents/upload
```

### Classification
```
POST /documents/{document_id}/classify
```

### Key-Value Extraction
```
POST /documents/{document_id}/extract
```

### Question Answering
```
POST /documents/{document_id}/ask
```

### Unified Pipeline (one-call processing)
```
POST /documents/process
POST /documents/{document_id}/process
```

### Example Unified Response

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

---

## 🖥️ Gradio Demo

The interactive demo at [`demo/app.py`](demo/app.py) provides:

- 📤 **PDF upload** — drag-and-drop interface
- 🖼️ **Page preview** — rendered page images
- 🔑 **Structured extraction** — JSON inspection panel
- 💬 **Follow-up Q&A** — natural-language questions over the processed document

The demo is backed by **the same orchestration layer** as the REST API — no separate logic.

---

## 🧪 Testing & Evaluation

### Run Tests
```bash
source .venv/bin/activate
pytest
```

Current coverage:
- ✅ All API routes verified
- ✅ Unified pipeline verified end-to-end
- ✅ Gradio demo import and callback path smoke-tested

### Benchmark a Single PDF
```bash
source .venv/bin/activate
python scripts/benchmark_pipeline.py path/to/document.pdf \
    --runs 3 \
    --question "What is the total due?"
```

### Evaluate Against Local Samples
Set up sample folders as documented in [`data/raw/samples/README.md`](data/raw/samples/README.md), then:
```bash
source .venv/bin/activate
python scripts/evaluate_pipeline.py --samples-dir data/raw/samples
```

---

## 💡 Design Notes

- **OCR is the foundation.** Classification, extraction, and Q&A all depend on reliable word boxes and accurate page rendering. Improving OCR quality directly improves every downstream module.
- **Extraction is currently invoice/receipt-optimized.** Generic forms and contracts are not yet deeply supervised.
- **LayoutLMv3 paths are checkpoint-dependent.** The integration is present and fully wired; production-grade accuracy requires fine-tuned checkpoints (not bundled).
- **QA defaults to fast baseline.** The HuggingFace document QA model is available as an opt-in via `QA_USE_HF_MODEL=true`.
- **Multi-page support works**, but performance is strongest on shorter, invoice-style documents.

---

## ⚠️ Current Limitations

| Area | Limitation |
|---|---|
| **Extraction scope** | Contracts and generic forms lack deep supervised training |
| **QA accuracy** | Default path favors response speed over maximum model quality |
| **Checkpoints** | Fine-tuned classification/extraction checkpoints are not bundled |
| **Noisy scans** | Accuracy degrades on skewed, low-resolution, or noisy input |

---

## 🗺️ Roadmap

- [ ] Stronger extraction training on `cord-v2`-style supervision
- [ ] Improved contract and generic form coverage
- [ ] Rich Q&A span grounding back to page regions
- [ ] Deployment packaging and environment profiles
- [ ] Reproducible evaluation corpus with published metrics

---

## 📚 References

- [LayoutLMv3 — Hugging Face Model Card](https://huggingface.co/microsoft/layoutlmv3-base)
- [impira/layoutlm-document-qa — Hugging Face Model Card](https://huggingface.co/impira/layoutlm-document-qa)
- [RVL-CDIP Dataset Card](https://huggingface.co/datasets/aharley/rvl_cdip)
- [CORD-v2 Dataset Card](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
- [HuggingFace Transformers — Document Question Answering](https://huggingface.co/docs/transformers/tasks/document_question_answering)
- [FastAPI Docs — Error Handling](https://fastapi.tiangolo.com/tutorial/handling-errors/)
- [FastAPI Docs — Middleware](https://fastapi.tiangolo.com/tutorial/middleware/)
- [Gradio Docs — Blocks](https://www.gradio.app/docs/gradio/blocks)
- [PyMuPDF Docs — OCR & Text Extraction](https://pymupdf.qubitpi.org/en/latest/recipes-ocr.html)

---

## 📜 License & Usage

> **Important:** Before distributing a production version, review the licenses and usage terms of all dependencies, including:
> - Hugging Face models and datasets listed above
> - Tesseract language data
> - Any additional fine-tuned checkpoints or sample documents you bundle

This is especially relevant if you plan to **commercialize the project** or redistribute trained checkpoints.

---

<div align="center">

Made with ❤️ using **LayoutLMv3**, **FastAPI**, and **PyMuPDF**

</div>
