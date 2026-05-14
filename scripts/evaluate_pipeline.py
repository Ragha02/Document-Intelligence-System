from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from starlette.datastructures import Headers, UploadFile

from src.pipeline.service import DocumentPipeline


def build_upload_file(path: Path) -> UploadFile:
    file_handle = path.open("rb")
    return UploadFile(
        filename=path.name,
        file=file_handle,
        headers=Headers({"content-type": "application/pdf"}),
    )


def load_expected(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


async def evaluate(samples_dir: Path) -> None:
    pipeline = DocumentPipeline()
    sample_dirs = sorted(path for path in samples_dir.iterdir() if path.is_dir())

    if not sample_dirs:
        print("No sample directories found.")
        return

    total = 0
    exact_matches = 0

    for sample_dir in sample_dirs:
        pdf_path = sample_dir / "document.pdf"
        expected_path = sample_dir / "expected.json"
        if not pdf_path.exists() or not expected_path.exists():
            print(f"skip={sample_dir.name} reason=missing document.pdf or expected.json")
            continue

        expected = load_expected(expected_path)
        upload = build_upload_file(pdf_path)
        try:
            unified = await pipeline.ingest_and_run(upload, question=expected.get("question"))
        finally:
            await upload.close()

        predicted = unified.extraction.key_values
        ground_truth = expected.get("key_values", {})

        sample_total = len(ground_truth)
        sample_matches = sum(
            1 for key, value in ground_truth.items() if predicted.get(key) == value
        )
        total += sample_total
        exact_matches += sample_matches

        print(
            f"sample={sample_dir.name} matched={sample_matches}/{sample_total} "
            f"classification={unified.classification.label}"
        )

        if expected.get("question"):
            print(f"qa_answer={unified.qa.answer.answer if unified.qa else 'n/a'}")

    accuracy = (exact_matches / total) if total else 0.0
    print(f"field_exact_match={accuracy:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extraction on local sample documents.")
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path("data/raw/samples"),
    )
    args = parser.parse_args()
    asyncio.run(evaluate(args.samples_dir))


if __name__ == "__main__":
    main()
