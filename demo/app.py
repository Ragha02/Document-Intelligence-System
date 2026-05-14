import json
import tempfile
import sys
from pathlib import Path
import asyncio

import gradio as gr

# Ensure the root directory is in sys.path so 'src' can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline.service import DocumentPipeline

pipeline = DocumentPipeline()

DEMO_CSS = """
/* Font and container styling */
.gradio-container {
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    background: #f8fafc !important;
}

/* Sleek Panel styling */
.glass-panel {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04) !important;
    padding: 24px !important;
    transition: box-shadow 0.3s ease;
}
.glass-panel:hover {
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.08) !important;
}

/* Primary buttons with sleek styling */
.run-button {
    background: linear-gradient(135deg, #3b82f6, #2563eb) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25) !important;
    transition: all 0.2s ease !important;
}
.run-button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35) !important;
}

/* Headers */
.main-header {
    margin-bottom: 1.5rem !important;
}
.main-header h1 {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    color: #0f172a !important;
    margin-bottom: 0.25rem !important;
}
.main-header p {
    color: #64748b !important;
    font-size: 1.1rem !important;
    margin-top: 0 !important;
}

/* Markdown results formatting */
.result-block {
    background: #f1f5f9 !important;
    border-radius: 12px !important;
    padding: 16px !important;
    border: 1px solid #e2e8f0 !important;
    margin-top: 1rem !important;
}
.result-block h3 {
    margin-top: 0 !important;
    color: #1e293b !important;
}
"""

def _result_markdown(result: dict) -> str:
    document = result["document"]
    classification = result["classification"]
    extraction = result["extraction"]

    md = f"""### 📊 Document Summary
- **Filename:** `{document['filename']}`
- **Pages:** `{document['page_count']}`
- **Type:** `{classification['label'].upper()}` *(Conf: {classification['confidence']:.2f})*

### 📋 Extracted Fields
"""
    if extraction["fields"]:
        for field in extraction["fields"]:
            md += f"- **{field['name']}**: `{field['value']}` *(Conf: {field['confidence']:.2f})*\n"
    else:
        md += "*- No structured fields found.*\n"

    return md

def _qa_markdown(result: dict) -> str:
    qa = result.get("qa")
    if not qa:
        return "*(No question asked yet. Use the input below to ask something about the document.)*"

    answer = qa["answer"]
    return f"""**Question:** {qa['question']}

**Answer:** `{answer['answer']}` *(Confidence: {answer['confidence']:.2f})*
"""

def _preview_images(result: dict) -> list[str]:
    return [page["image_path"] for page in result["document"]["pages"]]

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
    return asyncio.run(pipeline.ingest_and_run(upload_file, question=question))

def _process_document(file_path: str, question: str) -> tuple[str, str, str, list[str], str]:
    if not file_path:
        raise gr.Error("Please upload a PDF first.")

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
        raise gr.Error("Please process a document first.")
    if not question.strip():
        raise gr.Error("Please enter a question.")

    unified = pipeline.run_existing(document_id=document_id, question=question)
    return _qa_markdown(unified.model_dump(mode="json"))

def build_demo() -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]
    )

    with gr.Blocks(theme=theme, css=DEMO_CSS, title="Document Intelligence Studio") as demo:
        document_state = gr.State("")

        with gr.Column(elem_classes="main-header"):
            gr.Markdown("# 📄 Document Intelligence Studio")
            gr.Markdown("Upload a scanned PDF to extract structured data, classify the document, and ask natural language questions.")

        with gr.Row():
            # Left Panel - Upload and Controls
            with gr.Column(scale=4):
                with gr.Group(elem_classes="glass-panel"):
                    file_input = gr.File(
                        label="Upload Document",
                        file_types=[".pdf"],
                        type="filepath",
                        elem_id="file-upload"
                    )
                    
                    initial_question = gr.Textbox(
                        label="Initial Question (Optional)",
                        placeholder="e.g., What is the total amount due?",
                        lines=1
                    )
                    
                    run_button = gr.Button("Analyze Document", elem_classes="run-button")
                
                with gr.Group(elem_classes="glass-panel"):
                    summary_output = gr.Markdown("### 📊 Document Summary\n*Upload a document to see the analysis.*", elem_classes="result-block")

            # Right Panel - Tabs for Deep Dive
            with gr.Column(scale=8):
                with gr.Tabs(elem_classes="glass-panel"):
                    with gr.Tab("🔠 Extracted JSON"):
                        key_values_output = gr.Code(
                            label="Structured Key-Value Pairs",
                            language="json",
                            interactive=False
                        )
                    
                    with gr.Tab("💬 Document Q&A"):
                        with gr.Group(elem_classes="result-block"):
                            qa_output = gr.Markdown("*(No question asked yet)*")
                        
                        gr.Markdown("---")
                        
                        with gr.Row():
                            ask_input = gr.Textbox(
                                placeholder="Ask a follow-up question about the processed document...",
                                lines=1,
                                scale=4,
                                show_label=False
                            )
                            ask_button = gr.Button("Ask", elem_classes="run-button", scale=1)
                            
                    with gr.Tab("👁️ Page Preview"):
                        preview_output = gr.Gallery(
                            label="Rendered Pages",
                            columns=2,
                            height=600,
                            object_fit="contain"
                        )

        run_button.click(
            fn=_process_document,
            inputs=[file_input, initial_question],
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
