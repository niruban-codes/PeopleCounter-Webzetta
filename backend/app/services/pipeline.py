from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.core.telemetry import HardwareEnvironment, current_process_rss_mb
from app.cv.annotator import FrameAnnotator
from app.cv.detector import PersonDetector
from app.cv.tracker import SupervisionByteTracker
from app.domain.counting_engine import CountingEngine
from app.domain.models import CountingBoundary, CountingSummary, TrackedObject
from app.video.io import CFRH264VideoWriter, VideoMetadata, iter_canonical_frames

ProgressCallback = Callable[[float, str], None]


@dataclass(slots=True)
class TrajectoryCacheEntry:
    frames_tracks: list[list[TrackedObject]]
    inference_sec: float
    total_frames: int
    detector_model: str
    tracker_model: str


@dataclass(slots=True)
class ProcessingTelemetry:
    total_processing_sec: float
    inference_sec: float
    encoding_sec: float
    frames_processed: int
    effective_fps: float
    used_trajectory_cache: bool
    peak_rss_mb: float
    detector_model: str
    tracker_model: str
    hardware: HardwareEnvironment


@dataclass(slots=True)
class PipelineExecutionResult:
    summary: CountingSummary
    telemetry: ProcessingTelemetry


class VideoProcessingPipeline:
    """
    Two-stage O(1)-frame-memory Computer Vision pipeline:
    - Stage A: Decode -> YOLO11n Person Detection -> ByteTrack Multi-Object Tracking
    - Stage B: Pure CountingEngine FSM -> FrameAnnotator HUD -> PyAV CFR H.264 Encoding
    """

    def __init__(
        self,
        detector: PersonDetector,
        hardware_env: HardwareEnvironment,
        max_frames: int = 3600,
        tracker_activation_threshold: float = 0.35,
        tracker_lost_buffer_seconds: float = 1.2,
        tracker_min_matching_threshold: float = 0.80,
    ) -> None:
        self.detector = detector
        self.hardware_env = hardware_env
        self.max_frames = max_frames
        self.tracker_activation_threshold = tracker_activation_threshold
        self.tracker_lost_buffer_seconds = tracker_lost_buffer_seconds
        self.tracker_min_matching_threshold = tracker_min_matching_threshold

    def extract_trajectories(
        self,
        video_path: Path,
        metadata: VideoMetadata,
        on_progress: ProgressCallback | None = None,
    ) -> TrajectoryCacheEntry:
        tracker = SupervisionByteTracker(
            fps=metadata.fps,
            track_activation_threshold=self.tracker_activation_threshold,
            lost_buffer_seconds=self.tracker_lost_buffer_seconds,
            minimum_matching_threshold=self.tracker_min_matching_threshold,
        )
        est = max(1, metadata.estimated_frames)
        frames_tracks: list[list[TrackedObject]] = []
        t0 = time.perf_counter()

        for frame_idx, frame_bgr in iter_canonical_frames(video_path, metadata, max_frames=self.max_frames):
            detections = self.detector.detect(frame_bgr)
            tracked = tracker.update(frame_idx, detections)
            frames_tracks.append(tracked)

            if on_progress is not None and (frame_idx % 5 == 0 or frame_idx == est - 1):
                ratio = min(0.99, (frame_idx + 1) / float(est))
                on_progress(
                    round(0.72 * ratio, 3),
                    f"Detecting & tracking people (frame {frame_idx + 1}/{est})",
                )

        inference_sec = round(time.perf_counter() - t0, 3)
        return TrajectoryCacheEntry(
            frames_tracks=frames_tracks,
            inference_sec=inference_sec,
            total_frames=len(frames_tracks),
            detector_model=self.detector.model_name,
            tracker_model=tracker.tracker_name,
        )

    def count_and_render(
        self,
        video_path: Path,
        output_video_path: Path,
        metadata: VideoMetadata,
        boundary: CountingBoundary,
        trajectories: TrajectoryCacheEntry,
        used_cache: bool,
        overall_start_perf: float,
        on_progress: ProgressCallback | None = None,
    ) -> PipelineExecutionResult:
        engine = CountingEngine(
            boundary=boundary,
            frame_width=metadata.width,
            frame_height=metadata.height,
            fps=metadata.fps,
        )
        annotator = FrameAnnotator(
            boundary=boundary,
            h_pos=engine.h_pos,
            h_neg=engine.h_neg,
        )

        total_frames = max(1, trajectories.total_frames)
        progress_base = 0.05 if used_cache else 0.72
        progress_span = 0.95 if used_cache else 0.28

        t_enc_start = time.perf_counter()
        with CFRH264VideoWriter(
            output_path=output_video_path,
            width=metadata.width,
            height=metadata.height,
            fps=metadata.fps,
        ) as writer:
            for frame_idx, frame_bgr in iter_canonical_frames(video_path, metadata, max_frames=self.max_frames):
                tracked_objs = (
                    trajectories.frames_tracks[frame_idx] if frame_idx < len(trajectories.frames_tracks) else []
                )
                snapshot = engine.process_frame(frame_idx, tracked_objs)
                annotated_bgr = annotator.annotate(frame_bgr, snapshot)
                writer.write_frame(annotated_bgr)

                if on_progress is not None and (frame_idx % 8 == 0 or frame_idx == total_frames - 1):
                    ratio = min(1.0, (frame_idx + 1) / float(total_frames))
                    on_progress(
                        round(progress_base + progress_span * ratio, 3),
                        f"Evaluating crossings & encoding H.264 video (frame {frame_idx + 1}/{total_frames})",
                    )

        encoding_sec = round(time.perf_counter() - t_enc_start, 3)
        total_sec = round(time.perf_counter() - overall_start_perf, 3)
        summary = engine.summary()
        effective_fps = round(summary.total_frames / max(0.001, total_sec), 2)

        telemetry = ProcessingTelemetry(
            total_processing_sec=total_sec,
            inference_sec=0.0 if used_cache else trajectories.inference_sec,
            encoding_sec=encoding_sec,
            frames_processed=summary.total_frames,
            effective_fps=effective_fps,
            used_trajectory_cache=used_cache,
            peak_rss_mb=current_process_rss_mb(),
            detector_model=trajectories.detector_model,
            tracker_model=trajectories.tracker_model,
            hardware=self.hardware_env,
        )
        if on_progress is not None:
            on_progress(1.0, "Completed")

        return PipelineExecutionResult(summary=summary, telemetry=telemetry)
