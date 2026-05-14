from __future__ import annotations

import argparse
import asyncio
import statistics
import time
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


async def benchmark(path: Path, runs: int, question: str | None) -> None:
    pipeline = DocumentPipeline()
    durations: list[float] = []

    for _ in range(runs):
        upload = build_upload_file(path)
        started_at = time.perf_counter()
        try:
            await pipeline.ingest_and_run(upload, question=question)
        finally:
            await upload.close()
        durations.append((time.perf_counter() - started_at) * 1000)

    print(f"file={path}")
    print(f"runs={runs}")
    print(f"mean_ms={statistics.mean(durations):.2f}")
    print(f"median_ms={statistics.median(durations):.2f}")
    print(f"min_ms={min(durations):.2f}")
    print(f"max_ms={max(durations):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the unified document pipeline.")
    parser.add_argument("pdf_path", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--question", type=str, default=None)
    args = parser.parse_args()
    asyncio.run(benchmark(args.pdf_path, args.runs, args.question))


if __name__ == "__main__":
    main()
