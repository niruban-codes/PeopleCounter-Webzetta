from __future__ import annotations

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
    ByteTrack multi-object tracker adapter with FPS-adaptive occlusion buffer.
    Uses two-stage high/low confidence Kalman + IoU association to maintain stable IDs
    across partial doorway occlusions without requiring GPU visual Re-ID.
    """

    def __init__(
        self,
        fps: float,
        track_activation_threshold: float = 0.25,
        lost_buffer_seconds: float = 1.2,
        minimum_matching_threshold: float = 0.80,
        minimum_consecutive_frames: int = 1,
    ) -> None:
        self.fps = max(1, int(round(fps)))
        self.track_activation_threshold = track_activation_threshold
        self.lost_track_buffer = max(8, int(round(lost_buffer_seconds * fps)))
        self.minimum_matching_threshold = minimum_matching_threshold
        self.minimum_consecutive_frames = minimum_consecutive_frames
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
            results.append(
                TrackedObject(
                    track_id=int(tid),
                    bbox=BoundingBox(
                        x_min=float(xyxy_row[0]),
                        y_min=float(xyxy_row[1]),
                        x_max=float(xyxy_row[2]),
                        y_max=float(xyxy_row[3]),
                    ),
                    confidence=round(float(score), 4),
                    frame_index=frame_index,
                )
            )
        return results
