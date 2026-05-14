from __future__ import annotations

import json
import tempfile
from pathlib import Path

import gradio as gr

from src.pipeline.service import DocumentPipeline

pipeline = DocumentPipeline()

DEMO_CSS = """
:root {
  --paper: #f5efe2;
  --ink: #1d1b19;
  --accent: #9b3d2e;
  --accent-soft: #dfc3a4;
  --panel: rgba(255, 252, 246, 0.88);
  --line: rgba(29, 27, 25, 0.1);
}

.gradio-container {
  background:
    radial-gradient(circle at top left, rgba(155, 61, 46, 0.14), transparent 30%),
    radial-gradient(circle at bottom right, rgba(116, 140, 171, 0.12), transparent 25%),
    linear-gradient(180deg, #f7f1e7 0%, #efe4d1 100%);
  color: var(--ink);
  font-family: Georgia, "Iowan Old Style", "Palatino Linotype", serif;
}

#hero-card,
#result-card,
#qa-card,
#preview-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 24px;
  box-shadow: 0 18px 60px rgba(61, 43, 31, 0.08);
}

#run-btn {
  background: linear-gradient(135deg, #9b3d2e 0%, #bf5b3d 100%);
  border: none;
}
"""


def _result_markdown(result: dict) -> str:
    document = result["document"]
    classification = result["classification"]
    extraction = result["extraction"]

    lines = [
        "## Document Summary",
        f"**Filename:** `{document['filename']}`",
        f"**Pages:** `{document['page_count']}`",
        f"**OCR engine:** `{document['ocr_engine']}`",
        f"**Predicted type:** `{classification['label']}` ({classification['confidence']:.2f})",
        "",
        "## Extracted Fields",
    ]

    if extraction["fields"]:
        for field in extraction["fields"]:
            lines.append(
                f"- **{field['name']}**: `{field['value']}` ({field['confidence']:.2f})"
            )
    else:
        lines.append("- No structured fields found.")

    return "\n".join(lines)


def _qa_markdown(result: dict) -> str:
    qa = result.get("qa")
    if not qa:
        return "Ask a question after processing a document to see an answer here."

    answer = qa["answer"]
    return "\n".join(
        [
            "## Question Answering",
            f"**Question:** {qa['question']}",
            f"**Answer:** `{answer['answer']}`",
            f"**Engine:** `{qa['engine']}`",
            f"**Confidence:** `{answer['confidence']:.2f}`",
        ]
    )


def _preview_images(result: dict) -> list[str]:
    return [page["image_path"] for page in result["document"]["pages"]]


def _process_document(file_path: str, question: str) -> tuple[str, str, str, list[str], str]:
    if not file_path:
        raise gr.Error("Upload a PDF first.")

    with Path(file_path).open("rb") as handle:
        upload_file = gradio_uploadfile_from_path(handle, file_path)
        unified = run_pipeline_sync(upload_file, question or None)

    result = unified.model_dump(mode="json")
    return (
        _result_markdown(result),
        json.dumps(result["extraction"]["key_values"], indent=2),
        _qa_markdown(result),
        _preview_images(result),
        result["document"]["document_id"],
    )


def _ask_existing_question(document_id: str, question: str) -> str:
    if not document_id:
        raise gr.Error("Process a PDF before asking a follow-up question.")
    if not question.strip():
        raise gr.Error("Enter a question first.")

    unified = pipeline.run_existing(document_id=document_id, question=question)
    return _qa_markdown(unified.model_dump(mode="json"))


def gradio_uploadfile_from_path(handle, file_path: str):
    from starlette.datastructures import UploadFile

    temp_copy = tempfile.SpooledTemporaryFile()
    temp_copy.write(handle.read())
    temp_copy.seek(0)
    return UploadFile(
        filename=Path(file_path).name,
        file=temp_copy,
        headers={"content-type": "application/pdf"},
    )


def run_pipeline_sync(upload_file, question: str | None):
    import asyncio

    return asyncio.run(pipeline.ingest_and_run(upload_file, question=question))


def build_demo() -> gr.Blocks:
    with gr.Blocks(css=DEMO_CSS, title="Document Intelligence Demo") as demo:
        document_state = gr.State("")
        gr.Markdown(
            """
            # Document Intelligence Studio
            Upload a scanned PDF, inspect the OCR-aware classification and field extraction, and ask a document question in one workspace.
            """,
            elem_id="hero-card",
        )

        with gr.Row():
            with gr.Column(scale=4):
                with gr.Group(elem_id="hero-card"):
                    file_input = gr.File(
                        label="Upload PDF",
                        file_types=[".pdf"],
                        type="filepath",
                    )
                    question_input = gr.Textbox(
                        label="Optional Question",
                        placeholder="What is the total due?",
                        lines=2,
                    )
                    run_button = gr.Button("Process Document", variant="primary", elem_id="run-btn")

                with gr.Group(elem_id="qa-card"):
                    ask_input = gr.Textbox(
                        label="Follow-up Question",
                        placeholder="Ask a second question using the processed document",
                        lines=2,
                    )
                    ask_button = gr.Button("Ask Question", variant="secondary")

            with gr.Column(scale=6):
                with gr.Tab("Summary"):
                    summary_output = gr.Markdown(elem_id="result-card")
                with gr.Tab("Key Values"):
                    key_values_output = gr.Code(
                        label="Structured JSON",
                        language="json",
                        interactive=False,
                    )
                with gr.Tab("Preview"):
                    preview_output = gr.Gallery(
                        label="Rendered Pages",
                        columns=2,
                        height=480,
                        elem_id="preview-card",
                    )
                with gr.Tab("Q&A"):
                    qa_output = gr.Markdown(elem_id="qa-card")

        run_button.click(
            fn=_process_document,
            inputs=[file_input, question_input],
            outputs=[summary_output, key_values_output, qa_output, preview_output, document_state],
            show_progress="full",
        )
        ask_button.click(
            fn=_ask_existing_question,
            inputs=[document_state, ask_input],
            outputs=qa_output,
            show_progress="full",
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
