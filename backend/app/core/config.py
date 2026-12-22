from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    """Typed, environment-driven application configuration."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Webtezza People Counter"
    app_env: str = "production"
    host: str = "0.0.0.0"
    port: int = 7860

    # Security & abuse prevention limits (REQ-11: supports >= 15s, 720p, 25MB and full reference clips)
    max_upload_mb: int = Field(default=50, ge=1, le=250)
    max_duration_sec: float = Field(default=180.0, ge=15.0, le=600.0)
    max_frames: int = Field(default=5400, ge=300, le=18000)
    max_video_long_side: int = Field(default=1280, ge=480, le=1920)
    job_ttl_seconds: int = Field(default=1800, ge=60, le=86400)
    max_pending_jobs: int = Field(default=4, ge=1, le=20)
    rate_limit_uploads_per_min: int = Field(default=20, ge=2, le=300)
    allowed_origins: str = "*"

    # Paths
    storage_dir: Path = Field(default=BACKEND_ROOT / "storage")
    model_path: Path = Field(default=BACKEND_ROOT / "models" / "yolo11n.onnx")
    frontend_dist_dir: Path = Field(default=REPO_ROOT / "frontend" / "dist")

    # Computer Vision & Tracking parameters (tuned for far-person recall, low false positives, fast CPU)
    detection_conf_threshold: float = Field(default=0.20, ge=0.05, le=0.95)
    detection_iou_threshold: float = Field(default=0.55, ge=0.10, le=0.90)
    detection_input_size: int = Field(default=640, ge=320, le=1280)
    detection_frame_stride: int = Field(default=2, ge=1, le=4)
    tracker_activation_threshold: float = Field(default=0.34, ge=0.10, le=0.90)
    tracker_lost_buffer_seconds: float = Field(default=2.0, ge=0.2, le=5.0)
    tracker_min_matching_threshold: float = Field(default=0.88, ge=0.30, le=0.99)
    tracker_min_consecutive_frames: int = Field(default=1, ge=1, le=5)
    onnx_intra_op_threads: int = Field(default=0, ge=0, le=16)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def resolved_model_path(self) -> Path:
        if self.model_path.is_absolute():
            return self.model_path
        candidate = BACKEND_ROOT / self.model_path
        if candidate.exists():
            return candidate
        return REPO_ROOT / self.model_path


def get_settings() -> Settings:
    return Settings()
