"""Validated HTTP-service settings, separate from neural-network code."""
from dataclasses import dataclass, field
from math import isfinite
import os
from pathlib import Path

from asset_inventory.config import project_path


@dataclass(frozen=True)
class Settings:
    output_dir: Path = field(default_factory=lambda: project_path("outputs/api"))
    model_path: Path | None = None
    database_path: Path | None = None
    device: str | None = None
    image_size: int = 640
    max_file_bytes: int = 16 * 1024 * 1024
    max_request_bytes: int = 64 * 1024 * 1024
    max_images: int = 8
    max_pixels: int = 20_000_000
    max_match_pairs: int = 5000
    inference_queue_timeout: float = 15.0
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173",
                                     "http://localhost:3000", "http://127.0.0.1:3000")
    camera_dir: Path | None = None
    dataset_staging: Path | None = None
    allow_registration: bool = True

    def __post_init__(self):
        for value in (self.max_file_bytes, self.max_request_bytes, self.max_images, self.max_pixels, self.max_match_pairs):
            if value < 1:
                raise ValueError("Upload limits must be positive")
        if self.max_request_bytes < self.max_file_bytes:
            raise ValueError("Request limit must cover at least one file")
        if not isfinite(self.inference_queue_timeout) or not 0 < self.inference_queue_timeout <= 120:
            raise ValueError("Inference queue timeout must be greater than zero and at most 120 seconds")
        if not 32 <= self.image_size <= 1280 or self.image_size % 32:
            raise ValueError("Image size must be divisible by 32, between 32 and 1280")

    @classmethod
    def from_env(cls):
        model = os.getenv("ASSET_MODEL_PATH")
        origins = os.getenv("ASSET_CORS_ORIGINS")
        defaults = cls()
        return cls(
            output_dir=project_path(os.getenv("ASSET_OUTPUT_DIR", "outputs/api")),
            model_path=project_path(model) if model else None,
            database_path=project_path(os.environ["ASSET_DATABASE_PATH"]) if os.getenv("ASSET_DATABASE_PATH") else None,
            device=os.getenv("ASSET_DEVICE") or None,
            image_size=int(os.getenv("ASSET_IMAGE_SIZE", "640")),
            max_file_bytes=int(os.getenv("ASSET_MAX_FILE_MB", "16")) * 1024 * 1024,
            max_request_bytes=int(os.getenv("ASSET_MAX_REQUEST_MB", "64")) * 1024 * 1024,
            max_images=int(os.getenv("ASSET_MAX_IMAGES", "8")),
            max_pixels=int(os.getenv("ASSET_MAX_PIXELS", "20000000")),
            max_match_pairs=int(os.getenv("ASSET_MAX_MATCH_PAIRS", "5000")),
            inference_queue_timeout=float(os.getenv("ASSET_INFERENCE_QUEUE_TIMEOUT", "15")),
            camera_dir=project_path(os.environ["ASSET_CAMERA_DIR"]) if os.getenv("ASSET_CAMERA_DIR") else None,
            dataset_staging=project_path(os.environ["ASSET_DATASET_STAGING_DIR"]) if os.getenv("ASSET_DATASET_STAGING_DIR") else None,
            allow_registration=os.getenv("ASSET_ALLOW_REGISTRATION", "1") == "1",
            cors_origins=tuple(value.strip() for value in origins.split(",") if value.strip()) if origins is not None else defaults.cors_origins,
        )
