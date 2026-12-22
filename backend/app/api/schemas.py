from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PointSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(..., ge=0.0, le=10000.0)
    y: float = Field(..., ge=0.0, le=10000.0)


class CountingBoundarySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p1: PointSchema
    p2: PointSchema
    direction_sign: Literal[1, -1] = 1


class CountingZoneSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corners: list[PointSchema] = Field(..., min_length=4, max_length=4)
    direction_sign: Literal[1, -1] = 1
    direction_angle_deg: float | None = Field(default=None, ge=0.0, le=360.0)


class VideoUploadResponse(BaseModel):
    video_id: str
    width: int
    height: int
    fps: float
    duration_sec: float
    estimated_frames: int
    rotation_degrees: int
    codec_name: str
    file_size_mb: float
    preview_url: str
    default_boundary: CountingBoundarySchema
    default_zone: CountingZoneSchema


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str
    mode: Literal["LINE", "ZONE"] = "LINE"
    anchor_mode: Literal["CENTER", "FEET"] = "CENTER"
    boundary: CountingBoundarySchema | None = None
    zone: CountingZoneSchema | None = None
    use_cache: bool = True


class CrossingEventSchema(BaseModel):
    event_id: int
    track_id: int
    direction: Literal["IN", "OUT"]
    frame_index: int
    timestamp_sec: float
    crossing_point: PointSchema


class HardwareEnvironmentSchema(BaseModel):
    hosting_platform: str
    os_platform: str
    cpu_model: str
    logical_cpus: int
    effective_vcpus: float
    total_ram_mb: int
    container_ram_limit_mb: int | None
    onnx_threads_configured: int


class TelemetrySchema(BaseModel):
    total_processing_sec: float
    inference_sec: float
    encoding_sec: float
    frames_processed: int
    effective_fps: float
    used_trajectory_cache: bool
    peak_rss_mb: float
    detector_model: str
    tracker_model: str
    hardware: HardwareEnvironmentSchema


class CountingResultSchema(BaseModel):
    total_in: int
    total_out: int
    hysteresis_px: float
    fps: float
    total_frames: int
    events: list[CrossingEventSchema]


class JobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    status: Literal["QUEUED", "PROCESSING", "COMPLETED", "FAILED"]
    progress: float
    stage_message: str
    mode: Literal["LINE", "ZONE"] = "LINE"
    anchor_mode: Literal["CENTER", "FEET"] = "CENTER"
    boundary: CountingBoundarySchema | None = None
    zone: CountingZoneSchema | None = None
    annotated_video_url: str | None = None
    result: CountingResultSchema | None = None
    telemetry: TelemetrySchema | None = None
    error_message: str | None = None


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    model_path: str
    max_upload_mb: int
    max_duration_sec: float
    hardware: HardwareEnvironmentSchema
