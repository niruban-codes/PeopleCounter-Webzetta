from __future__ import annotations

import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from app.core.config import Settings
from app.core.security import SecurityValidationError, ensure_isolated_directory
from app.core.telemetry import HardwareEnvironment, probe_hardware_environment
from app.cv.detector import ONNXYOLODetector, PersonDetector
from app.domain.models import AnchorMode, BoundaryMode, CountingBoundary, CountingZone
from app.services.pipeline import (
    PipelineExecutionResult,
    TrajectoryCacheEntry,
    VideoProcessingPipeline,
)
from app.video.io import VideoMetadata, probe_and_extract_preview


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class _JobCancelledError(Exception):
    """Internal signal raised when a session is reset/deleted mid-processing."""


@dataclass(slots=True)
class VideoSession:
    video_id: str
    session_dir: Path
    source_path: Path
    preview_path: Path
    metadata: VideoMetadata
    file_size_bytes: int
    created_at: float = field(default_factory=time.time)
    trajectory_cache: TrajectoryCacheEntry | None = None
    cancelled: bool = False


@dataclass(slots=True)
class CountingJob:
    job_id: str
    video_id: str
    output_video_path: Path
    mode: BoundaryMode = BoundaryMode.LINE
    anchor_mode: AnchorMode = AnchorMode.CENTER
    boundary: CountingBoundary | None = None
    zone: CountingZone | None = None
    use_cache: bool = True
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    stage_message: str = "Queued for processing"
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    result: PipelineExecutionResult | None = None
    error_message: str | None = None


class JobManager:
    """
    Thread-safe ephemeral video session & processing job coordinator.
    Enforces single-worker bounded CPU inference, trajectory caching for fast line edits,
    explicit full state reset (REQ-05), and automatic 30-minute TTL file cleanup.
    """

    def __init__(
        self,
        settings: Settings,
        detector: PersonDetector | None = None,
    ) -> None:
        self.settings = settings
        self.storage_root = ensure_isolated_directory(settings.storage_dir)
        self.hardware_env: HardwareEnvironment = probe_hardware_environment(settings.onnx_intra_op_threads)
        self._detector = detector
        self._detector_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-worker")

        self._videos: dict[str, VideoSession] = {}
        self._jobs: dict[str, CountingJob] = {}

    def get_detector(self) -> PersonDetector:
        if self._detector is not None:
            return self._detector
        with self._detector_lock:
            if self._detector is None:
                self._detector = ONNXYOLODetector(
                    model_path=self.settings.resolved_model_path,
                    conf_threshold=self.settings.detection_conf_threshold,
                    iou_threshold=self.settings.detection_iou_threshold,
                    input_size=self.settings.detection_input_size,
                    intra_op_threads=self.settings.onnx_intra_op_threads,
                )
            return self._detector

    def register_uploaded_video(
        self,
        video_id: str,
        session_dir: Path,
        source_path: Path,
        file_size_bytes: int,
        replace_video_id: str | None = None,
    ) -> VideoSession:
        """Probe uploaded MP4, extract upright preview frame, and register session."""
        if replace_video_id:
            self.delete_video_session(replace_video_id)

        preview_path = session_dir / "preview.jpg"
        try:
            metadata = probe_and_extract_preview(
                video_path=source_path,
                preview_jpeg_path=preview_path,
                max_duration_sec=self.settings.max_duration_sec,
                max_frames=self.settings.max_frames,
                max_long_side=self.settings.max_video_long_side,
            )
        except Exception:
            shutil.rmtree(session_dir, ignore_errors=True)
            raise

        session = VideoSession(
            video_id=video_id,
            session_dir=session_dir,
            source_path=source_path,
            preview_path=preview_path,
            metadata=metadata,
            file_size_bytes=file_size_bytes,
        )
        with self._state_lock:
            self._videos[video_id] = session
        return session

    def get_video(self, video_id: str) -> VideoSession | None:
        with self._state_lock:
            return self._videos.get(video_id)

    def submit_job(
        self,
        video_id: str,
        boundary: CountingBoundary | None = None,
        zone: CountingZone | None = None,
        mode: BoundaryMode = BoundaryMode.LINE,
        anchor_mode: AnchorMode = AnchorMode.CENTER,
        use_cache: bool = True,
    ) -> CountingJob:
        with self._state_lock:
            session = self._videos.get(video_id)
            if session is None or not session.source_path.exists():
                raise SecurityValidationError(
                    "Uploaded video session not found or has expired. Please upload the video again.",
                    status_code=404,
                )

            active_count = sum(1 for j in self._jobs.values() if j.status in (JobStatus.QUEUED, JobStatus.PROCESSING))
            if active_count >= self.settings.max_pending_jobs:
                raise SecurityValidationError(
                    "Server processing queue is currently full. Please retry in a few seconds.",
                    status_code=429,
                )

            job_id = str(uuid.uuid4())
            output_path = session.session_dir / f"annotated_{job_id}.mp4"
            job = CountingJob(
                job_id=job_id,
                video_id=video_id,
                mode=mode,
                anchor_mode=anchor_mode,
                boundary=boundary,
                zone=zone,
                output_video_path=output_path,
                use_cache=use_cache,
            )
            self._jobs[job_id] = job

        self._executor.submit(self._execute_job, job_id)
        return job

    def get_job(self, job_id: str) -> CountingJob | None:
        with self._state_lock:
            return self._jobs.get(job_id)

    def delete_video_session(self, video_id: str) -> bool:
        """Delete a specific video session, its jobs, cached trajectories, and disk files (REQ-05)."""
        has_running_worker = False
        with self._state_lock:
            session = self._videos.pop(video_id, None)
            if session is not None:
                session.cancelled = True
                session.trajectory_cache = None
            related_jobs = [jid for jid, job in self._jobs.items() if job.video_id == video_id]
            for jid in related_jobs:
                job_obj = self._jobs.pop(jid, None)
                if job_obj is not None and job_obj.status == JobStatus.PROCESSING:
                    has_running_worker = True

        if session is not None:
            # If worker currently holds open PyAV handles, defer rmtree to _execute_job finally block
            if not has_running_worker:
                shutil.rmtree(session.session_dir, ignore_errors=True)
            return True
        return False

    def reset_all(self) -> int:
        """Purge all ephemeral sessions and cached state."""
        with self._state_lock:
            sessions = list(self._videos.values())
            self._videos.clear()
            self._jobs.clear()

        for session in sessions:
            session.trajectory_cache = None
            shutil.rmtree(session.session_dir, ignore_errors=True)
        return len(sessions)

    def purge_expired(self) -> int:
        """TTL janitor removing sessions older than job_ttl_seconds."""
        cutoff = time.time() - self.settings.job_ttl_seconds
        expired_ids: list[str] = []
        with self._state_lock:
            for vid, session in self._videos.items():
                # Do not delete a session that currently has an actively running job
                has_active_job = any(
                    j.video_id == vid and j.status in (JobStatus.QUEUED, JobStatus.PROCESSING)
                    for j in self._jobs.values()
                )
                if not has_active_job and session.created_at < cutoff:
                    expired_ids.append(vid)

        for vid in expired_ids:
            self.delete_video_session(vid)
        return len(expired_ids)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _execute_job(self, job_id: str) -> None:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            session = self._videos.get(job.video_id)
            if session is None:
                job.status = JobStatus.FAILED
                job.error_message = "Video session was reset before processing started."
                return
            job.status = JobStatus.PROCESSING
            job.progress = 0.02
            job.stage_message = "Initializing computer vision pipeline"

        def _update_progress(progress: float, message: str) -> None:
            with self._state_lock:
                if session.cancelled or job.video_id not in self._videos:
                    raise _JobCancelledError("Video session was reset during processing.")
                active_job = self._jobs.get(job_id)
                if active_job is None:
                    raise _JobCancelledError("Job was cancelled.")
                active_job.progress = max(active_job.progress, min(1.0, progress))
                active_job.stage_message = message

        overall_t0 = time.perf_counter()
        try:
            detector = self.get_detector()
            pipeline = VideoProcessingPipeline(
                detector=detector,
                hardware_env=self.hardware_env,
                max_frames=self.settings.max_frames,
                detection_frame_stride=self.settings.detection_frame_stride,
                tracker_activation_threshold=self.settings.tracker_activation_threshold,
                tracker_lost_buffer_seconds=self.settings.tracker_lost_buffer_seconds,
                tracker_min_matching_threshold=self.settings.tracker_min_matching_threshold,
                tracker_min_consecutive_frames=self.settings.tracker_min_consecutive_frames,
            )

            cached = session.trajectory_cache if job.use_cache else None
            if cached is None:
                result, fresh_cache = pipeline.run_single_pass_fused(
                    video_path=session.source_path,
                    output_video_path=job.output_video_path,
                    metadata=session.metadata,
                    boundary=job.boundary,
                    zone=job.zone,
                    anchor_mode=job.anchor_mode,
                    overall_start_perf=overall_t0,
                    on_progress=_update_progress,
                )
                with self._state_lock:
                    if not session.cancelled and job.video_id in self._videos:
                        session.trajectory_cache = fresh_cache
            else:
                result = pipeline.count_and_render(
                    video_path=session.source_path,
                    output_video_path=job.output_video_path,
                    metadata=session.metadata,
                    boundary=job.boundary,
                    zone=job.zone,
                    anchor_mode=job.anchor_mode,
                    trajectories=cached,
                    used_cache=True,
                    overall_start_perf=overall_t0,
                    on_progress=_update_progress,
                )

            with self._state_lock:
                active_job = self._jobs.get(job_id)
                if active_job is not None and not session.cancelled:
                    active_job.status = JobStatus.COMPLETED
                    active_job.progress = 1.0
                    active_job.stage_message = "Completed"
                    active_job.completed_at = time.time()
                    active_job.result = result
        except Exception as exc:
            job.output_video_path.unlink(missing_ok=True)
            with self._state_lock:
                active_job = self._jobs.get(job_id)
                if active_job is not None:
                    active_job.status = JobStatus.FAILED
                    active_job.completed_at = time.time()
                    active_job.error_message = str(exc) or "Unexpected video processing error."
                    active_job.stage_message = "Processing failed"
        finally:
            if session.cancelled:
                shutil.rmtree(session.session_dir, ignore_errors=True)
