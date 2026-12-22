from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.api.schemas import (
    CountingBoundarySchema,
    CountingResultSchema,
    CountingZoneSchema,
    CreateJobRequest,
    CrossingEventSchema,
    HardwareEnvironmentSchema,
    HealthResponse,
    JobStatusResponse,
    PointSchema,
    ResetRequest,
    TelemetrySchema,
    VideoUploadResponse,
)
from app.core.security import (
    SecurityValidationError,
    ensure_isolated_directory,
    save_upload_stream_safely,
    validate_uuid_id,
)
from app.domain.geometry import (
    MIN_BOUNDARY_LENGTH_PX,
    MIN_ZONE_AREA_PX2,
    boundary_length,
    polygon_area,
)
from app.domain.models import AnchorMode, BoundaryMode, CountingBoundary, CountingZone, Point
from app.services.job_manager import CountingJob, JobManager, JobStatus

router = APIRouter(prefix="/api/v1", tags=["people-counter"])


def _get_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def _serialize_job(job: CountingJob) -> JobStatusResponse:
    boundary_schema = (
        CountingBoundarySchema(
            p1=PointSchema(x=job.boundary.p1.x, y=job.boundary.p1.y),
            p2=PointSchema(x=job.boundary.p2.x, y=job.boundary.p2.y),
            direction_sign=1 if job.boundary.direction_sign >= 0 else -1,
        )
        if job.boundary is not None
        else None
    )
    zone_schema = (
        CountingZoneSchema(
            corners=[PointSchema(x=p.x, y=p.y) for p in job.zone.corners],
            direction_sign=1 if job.zone.direction_sign >= 0 else -1,
            direction_angle_deg=job.zone.direction_angle_deg,
        )
        if job.zone is not None
        else None
    )
    video_url = (
        f"/api/v1/jobs/{job.job_id}/video"
        if job.status == JobStatus.COMPLETED and job.output_video_path.exists()
        else None
    )

    result_schema: CountingResultSchema | None = None
    telemetry_schema: TelemetrySchema | None = None
    if job.result is not None:
        s = job.result.summary
        t = job.result.telemetry
        result_schema = CountingResultSchema(
            total_in=s.total_in,
            total_out=s.total_out,
            hysteresis_px=s.hysteresis_px,
            fps=s.fps,
            total_frames=s.total_frames,
            events=[
                CrossingEventSchema(
                    event_id=e.event_id,
                    track_id=e.track_id,
                    direction=e.direction.value,
                    frame_index=e.frame_index,
                    timestamp_sec=e.timestamp_sec,
                    crossing_point=PointSchema(
                        x=round(e.crossing_point.x, 1),
                        y=round(e.crossing_point.y, 1),
                    ),
                )
                for e in s.events
            ],
        )
        telemetry_schema = TelemetrySchema(
            total_processing_sec=t.total_processing_sec,
            inference_sec=t.inference_sec,
            encoding_sec=t.encoding_sec,
            frames_processed=t.frames_processed,
            effective_fps=t.effective_fps,
            used_trajectory_cache=t.used_trajectory_cache,
            peak_rss_mb=t.peak_rss_mb,
            detector_model=t.detector_model,
            tracker_model=t.tracker_model,
            hardware=HardwareEnvironmentSchema(**asdict(t.hardware)),
        )

    return JobStatusResponse(
        job_id=job.job_id,
        video_id=job.video_id,
        status=job.status.value,
        progress=job.progress,
        stage_message=job.stage_message,
        mode=job.mode.value,
        anchor_mode=job.anchor_mode.value,
        boundary=boundary_schema,
        zone=zone_schema,
        annotated_video_url=video_url,
        result=result_schema,
        telemetry=telemetry_schema,
        error_message=job.error_message,
    )


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    manager = _get_manager(request)
    model_path = manager.settings.resolved_model_path
    return HealthResponse(
        status="ok",
        model_ready=model_path.exists(),
        model_path=model_path.name,
        max_upload_mb=manager.settings.max_upload_mb,
        max_duration_sec=manager.settings.max_duration_sec,
        hardware=HardwareEnvironmentSchema(**asdict(manager.hardware_env)),
    )


@router.post("/videos", response_model=VideoUploadResponse, status_code=201)
async def upload_video(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    replace_video_id: Annotated[str | None, Form()] = None,
) -> VideoUploadResponse:
    manager = _get_manager(request)
    clean_replace_id: str | None = None
    if replace_video_id:
        clean_replace_id = validate_uuid_id(replace_video_id, "replace_video_id")

    video_id = str(uuid.uuid4())
    session_dir = ensure_isolated_directory(manager.storage_root / video_id)
    source_path = session_dir / "source.mp4"

    try:
        file_size = await save_upload_stream_safely(
            upload=file,
            dest_path=source_path,
            max_bytes=manager.settings.max_upload_bytes,
            max_mb=manager.settings.max_upload_mb,
        )
    except Exception:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise

    session = await asyncio.to_thread(
        manager.register_uploaded_video,
        video_id,
        session_dir,
        source_path,
        file_size,
        clean_replace_id,
    )
    meta = session.metadata

    # Sensible default horizontal counting line & 4-corner doorway zone
    default_boundary = CountingBoundarySchema(
        p1=PointSchema(x=round(meta.width * 0.15, 1), y=round(meta.height * 0.55, 1)),
        p2=PointSchema(x=round(meta.width * 0.85, 1), y=round(meta.height * 0.55, 1)),
        direction_sign=1,
    )
    default_zone = CountingZoneSchema(
        corners=[
            PointSchema(x=round(meta.width * 0.32, 1), y=round(meta.height * 0.35, 1)),
            PointSchema(x=round(meta.width * 0.68, 1), y=round(meta.height * 0.35, 1)),
            PointSchema(x=round(meta.width * 0.68, 1), y=round(meta.height * 0.72, 1)),
            PointSchema(x=round(meta.width * 0.32, 1), y=round(meta.height * 0.72, 1)),
        ],
        direction_sign=1,
    )

    return VideoUploadResponse(
        video_id=video_id,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        duration_sec=meta.duration_sec,
        estimated_frames=meta.estimated_frames,
        rotation_degrees=meta.rotation_degrees,
        codec_name=meta.codec_name,
        file_size_mb=round(file_size / (1024 * 1024), 2),
        preview_url=f"/api/v1/videos/{video_id}/preview.jpg",
        default_boundary=default_boundary,
        default_zone=default_zone,
    )


@router.get("/videos/{video_id}/preview.jpg")
async def get_video_preview(video_id: str, request: Request) -> FileResponse:
    clean_id = validate_uuid_id(video_id, "video_id")
    session = _get_manager(request).get_video(clean_id)
    if session is None or not session.preview_path.exists():
        raise HTTPException(status_code=404, detail="Video preview not found or expired.")
    return FileResponse(
        path=session.preview_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=1800"},
    )


@router.post("/jobs", response_model=JobStatusResponse, status_code=202)
async def create_counting_job(
    payload: CreateJobRequest,
    request: Request,
) -> JobStatusResponse:
    manager = _get_manager(request)
    clean_vid = validate_uuid_id(payload.video_id, "video_id")
    session = manager.get_video(clean_vid)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Uploaded video session not found or expired. Please re-upload.",
        )

    w, h = float(session.metadata.width), float(session.metadata.height)
    mode = BoundaryMode(payload.mode)
    anchor_mode = AnchorMode(payload.anchor_mode)

    boundary: CountingBoundary | None = None
    zone: CountingZone | None = None

    if mode == BoundaryMode.ZONE:
        if payload.zone is None or len(payload.zone.corners) != 4:
            raise SecurityValidationError("Zone mode requires exactly 4 corner points.", status_code=422)
        clamped_corners = tuple(
            Point(x=max(0.0, min(w, pt.x)), y=max(0.0, min(h, pt.y))) for pt in payload.zone.corners
        )
        zone = CountingZone(
            corners=(clamped_corners[0], clamped_corners[1], clamped_corners[2], clamped_corners[3]),
            direction_sign=payload.zone.direction_sign,
            direction_angle_deg=payload.zone.direction_angle_deg,
        )
        if polygon_area(zone.corners) < MIN_ZONE_AREA_PX2:
            raise SecurityValidationError(
                "Counting zone is too small. Drag the 4 corners wider apart.", status_code=422
            )
    else:
        if payload.boundary is None:
            raise SecurityValidationError("Line mode requires boundary endpoints p1 and p2.", status_code=422)
        p1 = Point(
            x=max(0.0, min(w, payload.boundary.p1.x)),
            y=max(0.0, min(h, payload.boundary.p1.y)),
        )
        p2 = Point(
            x=max(0.0, min(w, payload.boundary.p2.x)),
            y=max(0.0, min(h, payload.boundary.p2.y)),
        )
        boundary = CountingBoundary(
            p1=p1,
            p2=p2,
            direction_sign=payload.boundary.direction_sign,
        )
        if boundary_length(boundary) < MIN_BOUNDARY_LENGTH_PX:
            raise SecurityValidationError(
                f"Counting line must be at least {MIN_BOUNDARY_LENGTH_PX:.0f} pixels long.",
                status_code=422,
            )

    job = manager.submit_job(
        video_id=clean_vid,
        boundary=boundary,
        zone=zone,
        mode=mode,
        anchor_mode=anchor_mode,
        use_cache=payload.use_cache,
    )
    return _serialize_job(job)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
    clean_jid = validate_uuid_id(job_id, "job_id")
    job = _get_manager(request).get_job(clean_jid)
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found or expired.")
    return _serialize_job(job)


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
    """
    Server-Sent Events (SSE) progress stream.
    Keeps an active HTTP connection open while background worker runs so request-scoped
    serverless containers (e.g., Google Cloud Run) never throttle background CPU.
    """
    clean_jid = validate_uuid_id(job_id, "job_id")
    manager = _get_manager(request)
    if manager.get_job(clean_jid) is None:
        raise HTTPException(status_code=404, detail="Processing job not found.")

    async def _event_generator():
        while True:
            if await request.is_disconnected():
                break
            job = manager.get_job(clean_jid)
            if job is None:
                break
            data = _serialize_job(job).model_dump()
            yield f"data: {json.dumps(data)}\n\n"
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/{job_id}/video")
async def get_annotated_video(job_id: str, request: Request) -> FileResponse:
    """
    Serves completed H.264 MP4 via Starlette's native FileResponse, which provides full
    RFC 7233 206 Partial Content Range scrubbing required by Safari and Chrome <video>.
    """
    clean_jid = validate_uuid_id(job_id, "job_id")
    job = _get_manager(request).get_job(clean_jid)
    if job is None or job.status != JobStatus.COMPLETED or not job.output_video_path.exists():
        raise HTTPException(status_code=404, detail="Annotated output video not found.")
    return FileResponse(
        path=job.output_video_path,
        media_type="video/mp4",
        filename=f"people_counter_{clean_jid[:8]}.mp4",
        content_disposition_type="inline",
        headers={"Cache-Control": "private, max-age=1800"},
    )


@router.post("/reset")
async def reset_session_state(payload: ResetRequest, request: Request) -> dict[str, object]:
    """Explicit state reset endpoint clearing caller's counters, cached tracks, and files (REQ-05)."""
    manager = _get_manager(request)
    if payload.video_id:
        clean_vid = validate_uuid_id(payload.video_id, "video_id")
        removed = manager.delete_video_session(clean_vid)
        return {"reset": True, "removed_sessions": 1 if removed else 0}
    return {"reset": True, "removed_sessions": 0}
