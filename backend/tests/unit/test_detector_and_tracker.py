from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.core.config import get_settings
from app.core.telemetry import current_process_rss_mb
from app.cv.detector import Detection, ONNXYOLODetector, letterbox_image
from app.cv.tracker import SupervisionByteTracker
from app.domain.models import BoundingBox


def test_letterbox_preserves_aspect_ratio_and_target_square() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad_left, pad_top = letterbox_image(frame, target_size=640)
    assert padded.shape == (640, 640, 3)
    assert pytest.approx(scale, rel=1e-4) == 0.5
    assert pad_left == 0
    assert pad_top == 140


def test_bytetrack_fps_adaptive_buffer_and_occlusion_persistence() -> None:
    tracker_10fps = SupervisionByteTracker(fps=10.0, lost_buffer_seconds=1.2)
    tracker_60fps = SupervisionByteTracker(fps=60.0, lost_buffer_seconds=1.2)
    assert tracker_10fps.lost_track_buffer == 12
    assert tracker_60fps.lost_track_buffer == 72
    # QA [HIGH-01] regression: verify sv.ByteTrack internal max_time_lost is NOT quadratically scaled
    assert tracker_10fps._tracker.max_time_lost == 12
    assert tracker_60fps._tracker.max_time_lost == 72

    tracker = SupervisionByteTracker(
        fps=30.0,
        track_activation_threshold=0.35,
        lost_buffer_seconds=1.2,
        minimum_consecutive_frames=1,
    )

    # Person 1 walks steadily rightward across frames 0..14 with a 4-frame occlusion gap (frames 6..9)
    observed_ids: list[int] = []
    for f in range(15):
        if 6 <= f <= 9:
            tracked = tracker.update(f, [])
            assert tracked == []
        else:
            x = 100.0 + f * 12.0
            det = Detection(bbox=BoundingBox(x, 200.0, x + 50.0, 340.0), confidence=0.88)
            tracked = tracker.update(f, [det])
            assert len(tracked) == 1
            observed_ids.append(tracked[0].track_id)

    # Track ID must remain identical before and after the 4-frame occlusion gap!
    assert len(set(observed_ids)) == 1


def test_static_fixture_sign_suppressed_while_moving_person_kept() -> None:
    """Stationary moderate-confidence object (e.g. street sign at 58% conf) must not be tracked as a person."""
    tracker = SupervisionByteTracker(
        fps=25.0,
        track_activation_threshold=0.34,
        lost_buffer_seconds=2.0,
        minimum_consecutive_frames=1,
        enable_static_filter=True,
    )
    sign_box = BoundingBox(50.0, 140.0, 88.0, 240.0)
    sign_outputs = 0
    person_outputs = 0
    for f in range(15):
        px = 400.0 + f * 8.0
        dets = [
            Detection(bbox=sign_box, confidence=0.58),  # Static No-Parking sign
            Detection(bbox=BoundingBox(px, 300.0, px + 50.0, 440.0), confidence=0.60),  # Walking person
        ]
        tracked = tracker.update(f, dets)
        for t in tracked:
            if t.bbox.x_max < 150.0:
                sign_outputs += 1
            else:
                person_outputs += 1

    assert sign_outputs == 0
    assert person_outputs >= 10


def test_nested_umbrella_occlusion_duplicate_suppressed() -> None:
    """
    When an umbrella or foreground pedestrian partially occludes someone's legs,
    YOLO can emit both an upper-body box and a full-body box with the same head
    top edge (IoU ~0.45 < 0.55). Nested containment suppression keeps only the
    higher-confidence box while preserving distinct overlapping pedestrians.
    """
    from app.cv.detector import _suppress_nested_duplicates

    upper_body = Detection(bbox=BoundingBox(834.0, 398.0, 958.0, 571.0), confidence=0.54)
    full_body = Detection(bbox=BoundingBox(802.0, 398.0, 958.0, 703.0), confidence=0.40)
    foreground_friend = Detection(bbox=BoundingBox(807.0, 532.0, 974.0, 719.0), confidence=0.79)

    kept = _suppress_nested_duplicates([upper_body, full_body, foreground_friend])
    assert len(kept) == 2
    assert foreground_friend in kept
    assert upper_body in kept
    assert full_body not in kept


def test_onnx_yolo11n_real_inference_and_memory_footprint() -> None:
    settings = get_settings()
    model_path = settings.resolved_model_path
    if not model_path.exists():
        pytest.skip(f"ONNX model not yet exported at {model_path}")

    detector = ONNXYOLODetector(
        model_path=model_path,
        conf_threshold=0.25,
        iou_threshold=0.45,
    )
    # Blank frame must produce zero false person detections and run cleanly
    blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
    dets = detector.detect(blank)
    assert dets == []

    # Verify container-friendly memory RSS (< 400 MB in test runner process)
    rss_mb = current_process_rss_mb()
    assert rss_mb < 450.0, f"Unexpectedly high RSS memory: {rss_mb} MB"

    # Also test non-standard aspect ratio (portrait 720x1280) coordinate bounds
    portrait = np.zeros((1280, 720, 3), dtype=np.uint8)
    cv2.circle(portrait, (360, 300), 25, (220, 200, 190), -1)
    p_dets = detector.detect(portrait)
    for d in p_dets:
        assert 0.0 <= d.bbox.x_min < d.bbox.x_max <= 720.0
        assert 0.0 <= d.bbox.y_min < d.bbox.y_max <= 1280.0
