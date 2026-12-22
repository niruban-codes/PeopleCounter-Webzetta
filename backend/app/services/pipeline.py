from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.core.telemetry import HardwareEnvironment, current_process_rss_mb
from app.cv.annotator import FrameAnnotator
from app.cv.detector import PersonDetector
from app.cv.tracker import SupervisionByteTracker
from app.domain.counting_engine import CountingEngine
from app.domain.models import (
    AnchorMode,
    BoundingBox,
    CountingBoundary,
    CountingSummary,
    CountingZone,
    FrameCountSnapshot,
    TrackedObject,
)
from app.domain.zone_counting_engine import ZoneCountingEngine
from app.video.io import CFRH264VideoWriter, VideoMetadata, iter_canonical_frames

ProgressCallback = Callable[[float, str], None]
_QUEUE_STOP = object()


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


def _resolve_adaptive_stride(fps: float, configured_stride: int) -> int:
    """
    Adaptive detection frame stride:
    - Keeps stride=1 for low-FPS clips (< 16 FPS) so fast movers aren't skipped.
    - Uses configured stride (default 2) for 20-35 FPS clips (~12-15 Hz detection).
    - Uses stride >= 3 for high-FPS 50-60 FPS clips (~15-20 Hz detection).
    """
    if configured_stride <= 1 or fps < 16.0:
        return 1
    if fps >= 48.0:
        return max(configured_stride, 3)
    return configured_stride


def _interpolate_tracks(
    prev_tracks: list[TrackedObject],
    next_tracks: list[TrackedObject],
    alpha: float,
    frame_index: int,
) -> list[TrackedObject]:
    """Smoothly interpolate tracked bounding boxes on skipped intermediate frames."""
    next_map = {t.track_id: t for t in next_tracks}
    blended: list[TrackedObject] = []
    for pt in prev_tracks:
        nt = next_map.get(pt.track_id)
        if nt is None:
            continue
        inv = 1.0 - alpha
        blended.append(
            TrackedObject(
                track_id=pt.track_id,
                bbox=BoundingBox(
                    x_min=pt.bbox.x_min * inv + nt.bbox.x_min * alpha,
                    y_min=pt.bbox.y_min * inv + nt.bbox.y_min * alpha,
                    x_max=pt.bbox.x_max * inv + nt.bbox.x_max * alpha,
                    y_max=pt.bbox.y_max * inv + nt.bbox.y_max * alpha,
                ),
                confidence=round(pt.confidence * inv + nt.confidence * alpha, 4),
                frame_index=frame_index,
            )
        )
    return blended


class VideoProcessingPipeline:
    """
    High-performance O(1)-frame-memory Computer Vision pipeline:
    - Single-Pass Fused Run (first execution): Decodes each frame ONCE, runs adaptive-stride
      YOLO11n + ByteTrack + CountingEngine + Cyber HUD Annotation + CFR H.264 Encoding in a
      single streaming pass while populating compact trajectory cache (~40 KB).
    - Cached Stage-B Re-Run (boundary/direction edits): Skips YOLO & ByteTrack completely and
      re-evaluates CountingEngine + re-encodes in a fast single pass.
    """

    def __init__(
        self,
        detector: PersonDetector,
        hardware_env: HardwareEnvironment,
        max_frames: int = 5400,
        detection_frame_stride: int = 2,
        tracker_activation_threshold: float = 0.28,
        tracker_lost_buffer_seconds: float = 1.2,
        tracker_min_matching_threshold: float = 0.80,
        tracker_min_consecutive_frames: int = 2,
    ) -> None:
        self.detector = detector
        self.hardware_env = hardware_env
        self.max_frames = max_frames
        self.detection_frame_stride = detection_frame_stride
        self.tracker_activation_threshold = tracker_activation_threshold
        self.tracker_lost_buffer_seconds = tracker_lost_buffer_seconds
        self.tracker_min_matching_threshold = tracker_min_matching_threshold
        self.tracker_min_consecutive_frames = tracker_min_consecutive_frames

    def _build_engine_and_annotator(
        self,
        metadata: VideoMetadata,
        boundary: CountingBoundary | None,
        zone: CountingZone | None,
        anchor_mode: AnchorMode,
    ) -> tuple[CountingEngine | ZoneCountingEngine, FrameAnnotator]:
        ratio = anchor_mode.vertical_ratio
        if zone is not None:
            engine = ZoneCountingEngine(
                zone=zone,
                frame_width=metadata.width,
                frame_height=metadata.height,
                fps=metadata.fps,
                anchor_vertical_ratio=ratio,
            )
            annotator = FrameAnnotator(zone=zone, anchor_vertical_ratio=ratio)
            return engine, annotator
        if boundary is None:
            raise ValueError("Either boundary or zone must be provided.")
        engine = CountingEngine(
            boundary=boundary,
            frame_width=metadata.width,
            frame_height=metadata.height,
            fps=metadata.fps,
            anchor_vertical_ratio=ratio,
        )
        annotator = FrameAnnotator(
            boundary=boundary,
            h_pos=engine.h_pos,
            h_neg=engine.h_neg,
            anchor_vertical_ratio=ratio,
        )
        return engine, annotator

    def run_single_pass_fused(
        self,
        video_path: Path,
        output_video_path: Path,
        metadata: VideoMetadata,
        boundary: CountingBoundary | None,
        overall_start_perf: float,
        zone: CountingZone | None = None,
        anchor_mode: AnchorMode = AnchorMode.FEET,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[PipelineExecutionResult, TrajectoryCacheEntry]:
        """Single-decode fused detection, tracking, counting, annotation, and H.264 encoding."""
        stride = _resolve_adaptive_stride(metadata.fps, self.detection_frame_stride)
        det_fps = metadata.fps / float(stride)

        tracker = SupervisionByteTracker(
            fps=det_fps,
            track_activation_threshold=self.tracker_activation_threshold,
            lost_buffer_seconds=self.tracker_lost_buffer_seconds,
            minimum_matching_threshold=self.tracker_min_matching_threshold,
            minimum_consecutive_frames=self.tracker_min_consecutive_frames,
        )
        engine, annotator = self._build_engine_and_annotator(
            metadata=metadata,
            boundary=boundary,
            zone=zone,
            anchor_mode=anchor_mode,
        )

        est = max(1, metadata.estimated_frames)
        frames_tracks: list[list[TrackedObject]] = []
        inference_accum = 0.0
        encoding_accum = 0.0

        # Small O(stride) buffer to linearly interpolate skipped frames
        pending_frames: list[tuple[int, object]] = []
        last_det_tracks: list[TrackedObject] = []

        # Bounded 6-frame producer->consumer queue overlaps annotation & H.264 encode with YOLO inference
        encode_q: queue.Queue[object] = queue.Queue(maxsize=6)
        consumer_error: list[BaseException] = []
        enc_time_box = [0.0]

        def _encode_worker() -> None:
            try:
                with CFRH264VideoWriter(
                    output_path=output_video_path,
                    width=metadata.width,
                    height=metadata.height,
                    fps=metadata.fps,
                ) as writer:
                    while True:
                        item = encode_q.get()
                        if item is _QUEUE_STOP:
                            break
                        f_bgr, snap = item  # type: ignore[misc]
                        t_e = time.perf_counter()
                        annotated = annotator.annotate(f_bgr, snap)
                        writer.write_frame(annotated)
                        enc_time_box[0] += time.perf_counter() - t_e
            except BaseException as exc:  # noqa: BLE001
                consumer_error.append(exc)
                while True:
                    try:
                        if encode_q.get_nowait() is _QUEUE_STOP:
                            break
                    except queue.Empty:
                        break

        def _enqueue(f_bgr: object, snap: FrameCountSnapshot) -> None:
            if consumer_error:
                raise consumer_error[0]
            encode_q.put((f_bgr, snap))

        worker_thread = threading.Thread(target=_encode_worker, name="h264-encode-worker", daemon=True)
        worker_thread.start()

        try:
            for frame_idx, frame_bgr in iter_canonical_frames(video_path, metadata, max_frames=self.max_frames):
                if stride == 1:
                    t_inf = time.perf_counter()
                    detections = self.detector.detect(frame_bgr)
                    tracked = tracker.update(frame_idx, detections)
                    inference_accum += time.perf_counter() - t_inf

                    frames_tracks.append(tracked)
                    snapshot = engine.process_frame(frame_idx, tracked)
                    _enqueue(frame_bgr, snapshot)
                elif frame_idx % stride == 0:
                    t_inf = time.perf_counter()
                    detections = self.detector.detect(frame_bgr)
                    curr_tracks = tracker.update(frame_idx, detections)
                    inference_accum += time.perf_counter() - t_inf

                    gap = len(pending_frames)
                    for step, (p_idx, p_bgr) in enumerate(pending_frames, start=1):
                        alpha = step / float(gap + 1)
                        interp = _interpolate_tracks(last_det_tracks, curr_tracks, alpha, p_idx)
                        frames_tracks.append(interp)
                        snap = engine.process_frame(p_idx, interp)
                        _enqueue(p_bgr, snap)
                    pending_frames.clear()

                    frames_tracks.append(curr_tracks)
                    snap = engine.process_frame(frame_idx, curr_tracks)
                    _enqueue(frame_bgr, snap)
                    last_det_tracks = curr_tracks
                else:
                    pending_frames.append((frame_idx, frame_bgr))

                if on_progress is not None and (frame_idx % 6 == 0 or frame_idx == est - 1):
                    ratio = min(0.99, (frame_idx + 1) / float(est))
                    on_progress(
                        round(ratio, 3),
                        f"Analyzing & encoding video (frame {frame_idx + 1}/{est})",
                    )

            if pending_frames:
                for p_idx, p_bgr in pending_frames:
                    carried = [
                        TrackedObject(
                            track_id=t.track_id,
                            bbox=t.bbox,
                            confidence=t.confidence,
                            frame_index=p_idx,
                        )
                        for t in last_det_tracks
                    ]
                    frames_tracks.append(carried)
                    snap = engine.process_frame(p_idx, carried)
                    _enqueue(p_bgr, snap)
                pending_frames.clear()
        finally:
            encode_q.put(_QUEUE_STOP)
            worker_thread.join()

        if consumer_error:
            raise consumer_error[0]

        encoding_accum = enc_time_box[0]
        engine.finalize()
        total_sec = round(time.perf_counter() - overall_start_perf, 3)
        summary = engine.summary()
        effective_fps = round(summary.total_frames / max(0.001, total_sec), 2)
        stride_note = f", stride={stride}x" if stride > 1 else ""

        cache_entry = TrajectoryCacheEntry(
            frames_tracks=frames_tracks,
            inference_sec=round(inference_accum, 3),
            total_frames=len(frames_tracks),
            detector_model=f"{self.detector.model_name}{stride_note}",
            tracker_model=tracker.tracker_name,
        )
        telemetry = ProcessingTelemetry(
            total_processing_sec=total_sec,
            inference_sec=round(inference_accum, 3),
            encoding_sec=round(encoding_accum, 3),
            frames_processed=summary.total_frames,
            effective_fps=effective_fps,
            used_trajectory_cache=False,
            peak_rss_mb=current_process_rss_mb(),
            detector_model=cache_entry.detector_model,
            tracker_model=cache_entry.tracker_model,
            hardware=self.hardware_env,
        )
        if on_progress is not None:
            on_progress(1.0, "Completed")

        return PipelineExecutionResult(summary=summary, telemetry=telemetry), cache_entry

    def extract_trajectories(
        self,
        video_path: Path,
        metadata: VideoMetadata,
        on_progress: ProgressCallback | None = None,
    ) -> TrajectoryCacheEntry:
        """Standalone Stage-A extractor (used by CLI evaluation scripts)."""
        stride = _resolve_adaptive_stride(metadata.fps, self.detection_frame_stride)
        det_fps = metadata.fps / float(stride)
        tracker = SupervisionByteTracker(
            fps=det_fps,
            track_activation_threshold=self.tracker_activation_threshold,
            lost_buffer_seconds=self.tracker_lost_buffer_seconds,
            minimum_matching_threshold=self.tracker_min_matching_threshold,
            minimum_consecutive_frames=self.tracker_min_consecutive_frames,
        )
        est = max(1, metadata.estimated_frames)
        frames_tracks: list[list[TrackedObject]] = []
        last_det_tracks: list[TrackedObject] = []
        pending_indices: list[int] = []
        t0 = time.perf_counter()

        for frame_idx, frame_bgr in iter_canonical_frames(video_path, metadata, max_frames=self.max_frames):
            if stride == 1 or frame_idx % stride == 0:
                detections = self.detector.detect(frame_bgr)
                curr_tracks = tracker.update(frame_idx, detections)
                gap = len(pending_indices)
                for step, p_idx in enumerate(pending_indices, start=1):
                    alpha = step / float(gap + 1)
                    frames_tracks.append(_interpolate_tracks(last_det_tracks, curr_tracks, alpha, p_idx))
                pending_indices.clear()
                frames_tracks.append(curr_tracks)
                last_det_tracks = curr_tracks
            else:
                pending_indices.append(frame_idx)

            if on_progress is not None and (frame_idx % 6 == 0 or frame_idx == est - 1):
                ratio = min(0.99, (frame_idx + 1) / float(est))
                on_progress(
                    round(0.72 * ratio, 3),
                    f"Detecting & tracking people (frame {frame_idx + 1}/{est})",
                )

        for p_idx in pending_indices:
            frames_tracks.append([TrackedObject(t.track_id, t.bbox, t.confidence, p_idx) for t in last_det_tracks])

        inference_sec = round(time.perf_counter() - t0, 3)
        stride_note = f", stride={stride}x" if stride > 1 else ""
        return TrajectoryCacheEntry(
            frames_tracks=frames_tracks,
            inference_sec=inference_sec,
            total_frames=len(frames_tracks),
            detector_model=f"{self.detector.model_name}{stride_note}",
            tracker_model=tracker.tracker_name,
        )

    def count_and_render(
        self,
        video_path: Path,
        output_video_path: Path,
        metadata: VideoMetadata,
        boundary: CountingBoundary | None,
        trajectories: TrajectoryCacheEntry,
        used_cache: bool,
        overall_start_perf: float,
        zone: CountingZone | None = None,
        anchor_mode: AnchorMode = AnchorMode.FEET,
        on_progress: ProgressCallback | None = None,
    ) -> PipelineExecutionResult:
        engine, annotator = self._build_engine_and_annotator(
            metadata=metadata,
            boundary=boundary,
            zone=zone,
            anchor_mode=anchor_mode,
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

        engine.finalize()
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
