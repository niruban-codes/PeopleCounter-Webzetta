from __future__ import annotations

import math
from typing import Protocol

import numpy as np
import supervision as sv

from app.cv.detector import Detection
from app.domain.models import BoundingBox, TrackedObject


class MultiObjectTracker(Protocol):
    """Port interface for frame-by-frame multi-person tracking."""

    @property
    def tracker_name(self) -> str: ...

    def update(self, frame_index: int, detections: list[Detection]) -> list[TrackedObject]: ...

    def reset(self) -> None: ...


class SupervisionByteTracker:
    """
    ByteTrack multi-object tracker adapter with FPS-adaptive occlusion buffer and
    motion-gated static-fixture suppression (filters stationary street signs, posters,
    and mannequins that YOLO occasionally misclassifies at moderate confidence).
    """

    def __init__(
        self,
        fps: float,
        track_activation_threshold: float = 0.28,
        lost_buffer_seconds: float = 1.2,
        minimum_matching_threshold: float = 0.80,
        minimum_consecutive_frames: int = 2,
        enable_static_filter: bool = True,
        static_min_displacement_px: float = 10.0,
        static_high_conf_bypass: float = 0.78,
    ) -> None:
        self.fps = max(1, int(round(fps)))
        self.track_activation_threshold = track_activation_threshold
        self.lost_track_buffer = max(8, int(round(lost_buffer_seconds * fps)))
        self.minimum_matching_threshold = minimum_matching_threshold
        self.minimum_consecutive_frames = minimum_consecutive_frames
        self.enable_static_filter = enable_static_filter
        self.static_min_displacement_px = static_min_displacement_px
        self.static_high_conf_bypass = static_high_conf_bypass
        self._origin_centers: dict[int, tuple[float, float]] = {}
        self._origin_bboxes: dict[int, BoundingBox] = {}
        self._confirmed_human_ids: set[int] = set()
        self._tracker = self._build_tracker()

    def _build_tracker(self) -> sv.ByteTrack:
        # Note: sv.ByteTrack internally computes max_time_lost = int(frame_rate / 30.0 * lost_track_buffer).
        # Because self.lost_track_buffer is already converted to exact frame counts for self.fps,
        # we pass frame_rate=30 so sv.ByteTrack does not double-scale by (fps / 30).
        return sv.ByteTrack(
            track_activation_threshold=self.track_activation_threshold,
            lost_track_buffer=self.lost_track_buffer,
            minimum_matching_threshold=self.minimum_matching_threshold,
            frame_rate=30,
            minimum_consecutive_frames=self.minimum_consecutive_frames,
        )

    @property
    def tracker_name(self) -> str:
        return f"ByteTrack (buffer={self.lost_track_buffer}f @ {self.fps}fps)"

    def reset(self) -> None:
        self._origin_centers.clear()
        self._origin_bboxes.clear()
        self._confirmed_human_ids.clear()
        self._tracker = self._build_tracker()

    def update(self, frame_index: int, detections: list[Detection]) -> list[TrackedObject]:
        if not detections:
            sv_dets = sv.Detections.empty()
        else:
            xyxy = np.array(
                [[d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max] for d in detections],
                dtype=np.float32,
            )
            conf = np.array([d.confidence for d in detections], dtype=np.float32)
            cls_ids = np.zeros(len(detections), dtype=np.int32)
            sv_dets = sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls_ids)

        tracked = self._tracker.update_with_detections(sv_dets)
        if len(tracked) == 0 or tracked.tracker_id is None:
            return []

        results: list[TrackedObject] = []
        confs = tracked.confidence if tracked.confidence is not None else np.ones(len(tracked), dtype=np.float32)
        for xyxy_row, tid, score in zip(tracked.xyxy, tracked.tracker_id, confs, strict=False):
            if tid is None:
                continue
            track_id = int(tid)
            conf_val = round(float(score), 4)
            bbox = BoundingBox(
                x_min=float(xyxy_row[0]),
                y_min=float(xyxy_row[1]),
                x_max=float(xyxy_row[2]),
                y_max=float(xyxy_row[3]),
            )

            origin_box_for_emit: BoundingBox | None = None
            if self.enable_static_filter and track_id not in self._confirmed_human_ids:
                cx = 0.5 * (bbox.x_min + bbox.x_max)
                cy = 0.5 * (bbox.y_min + bbox.y_max)
                origin = self._origin_centers.get(track_id)
                if origin is None:
                    self._origin_centers[track_id] = (cx, cy)
                    self._origin_bboxes[track_id] = bbox
                    disp = 0.0
                else:
                    disp = math.hypot(cx - origin[0], cy - origin[1])

                if conf_val >= self.static_high_conf_bypass or disp >= self.static_min_displacement_px:
                    self._confirmed_human_ids.add(track_id)
                    origin_box_for_emit = self._origin_bboxes.get(track_id)
                else:
                    # Suppress stationary moderate-confidence objects (signs, mannequins, racks) until they move
                    continue

            results.append(
                TrackedObject(
                    track_id=track_id,
                    bbox=bbox,
                    confidence=conf_val,
                    frame_index=frame_index,
                    origin_bbox=origin_box_for_emit,
                )
            )
        return results
