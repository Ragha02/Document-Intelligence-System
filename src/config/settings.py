from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Document Intelligence Pipeline"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    debug: bool = False
    data_dir: Path = Field(default=BASE_DIR / "data")
    upload_dir: Path = Field(default=BASE_DIR / "data" / "raw" / "uploads")
    render_dir: Path = Field(default=BASE_DIR / "data" / "interim" / "rendered")
    ocr_dir: Path = Field(default=BASE_DIR / "data" / "processed" / "ocr")
    ocr_dpi: int = 144
    classifier_model_id: str = "microsoft/layoutlmv3-base"
    classifier_checkpoint_dir: Path = Field(
        default=BASE_DIR / "models" / "checkpoints" / "layoutlmv3-rvl-cdip"
    )
    classifier_num_labels: int = 16
    extraction_dir: Path = Field(default=BASE_DIR / "data" / "processed" / "extractions")
    extractor_model_id: str = "microsoft/layoutlmv3-base"
    extractor_checkpoint_dir: Path = Field(
        default=BASE_DIR / "models" / "checkpoints" / "layoutlmv3-cord-v2"
    )
    qa_model_id: str = "impira/layoutlm-document-qa"
    qa_max_pages: int = 5
    qa_use_hf_model: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.render_dir.mkdir(parents=True, exist_ok=True)
    settings.ocr_dir.mkdir(parents=True, exist_ok=True)
    settings.extraction_dir.mkdir(parents=True, exist_ok=True)
    return settings
