"""Application configuration loaded from environment variables or .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for VisionPulse."""

    model_config = SettingsConfigDict(
        env_prefix="VISION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_title: str = "VisionPulse — Real-Time Object Detection"
    model_path: str = "yolov8n-oiv7.pt"
    backend: str = "auto"  # "auto", "ultralytics", or "onnx"
    default_confidence: float = 0.35
    default_iou: float = 0.45
    image_size: int = 640
    host: str = "0.0.0.0"
    port: int = 8000
    max_video_frames: int = 300
    static_dir: Path = Path(__file__).resolve().parent / "static"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
