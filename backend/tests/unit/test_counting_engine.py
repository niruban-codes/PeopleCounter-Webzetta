from __future__ import annotations

import pytest

from app.domain.counting_engine import CountingEngine
from app.domain.models import (
    BoundingBox,
    CountingBoundary,
    CrossingDirection,
    Point,
    TrackedObject,
)


def _box_at_anchor(x: float, y: float, w: float = 40.0, h: float = 100.0) -> BoundingBox:
    """Construct a BoundingBox whose 0.85 vertical anchor lands at exact (x, y)."""
    x_min = x - 0.5 * w
    x_max = x + 0.5 * w
    y_min = y - 0.85 * h
    y_max = y_min + h
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _track(tid: int, frame: int, x: float, y: float) -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        bbox=_box_at_anchor(x, y),
        confidence=0.9,
        frame_index=frame,
    )


# Horizontal doorway segment at y = 360 from x = 300 to x = 900 in a 1280x720@30fps video.
# With direction_sign = +1: tangent = (1, 0), unit_in_normal = (0, +1) -> moving DOWN (+y) is IN.
DOORWAY = CountingBoundary(p1=Point(300.0, 360.0), p2=Point(900.0, 360.0), direction_sign=1)


def _make_engine(boundary: CountingBoundary = DOORWAY) -> CountingEngine:
    return CountingEngine(
        boundary=boundary,
        frame_width=1280,
        frame_height=720,
        fps=30.0,
    )


def test_clean_in_crossing() -> None:
    engine = _make_engine()
    ys = [300, 320, 340, 355, 365, 380, 400]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(1, idx, 600.0, float(y))])

    assert engine.total_in == 1
    assert engine.total_out == 0
    assert len(engine.events) == 1
    assert engine.events[0].direction == CrossingDirection.IN
    assert engine.events[0].track_id == 1


def test_clean_out_crossing() -> None:
    engine = _make_engine()
    ys = [420, 395, 375, 362, 350, 335, 310]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(7, idx, 550.0, float(y))])

    assert engine.total_in == 0
    assert engine.total_out == 1
    assert engine.events[0].direction == CrossingDirection.OUT


def test_direction_sign_flip_inverts_in_and_out() -> None:
    flipped = CountingBoundary(p1=Point(300.0, 360.0), p2=Point(900.0, 360.0), direction_sign=-1)
    engine = _make_engine(boundary=flipped)
    # Moving DOWN (+y) when IN points UP (-y) must count as OUT
    ys = [300, 330, 355, 368, 390, 410]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(1, idx, 600.0, float(y))])

    assert engine.total_in == 0
    assert engine.total_out == 1


def test_enter_then_later_exit_counts_one_in_and_one_out() -> None:
    """PDF Section 04: A person who enters and later exits must contribute one event to each direction."""
    engine = _make_engine()
    # Walk IN (310 -> 415), linger inside, then walk OUT (415 -> 305)
    ys = [310, 335, 355, 370, 395, 415, 420, 418, 415, 410, 405, 395, 385, 375, 365, 355, 340, 315, 300]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(3, idx, 600.0, float(y))])

    assert engine.total_in == 1
    assert engine.total_out == 1
    assert [e.direction for e in engine.events] == [CrossingDirection.IN, CrossingDirection.OUT]


def test_approach_and_turn_back_inside_hysteresis_not_counted() -> None:
    """PDF Section 04: Do not count a person who approaches the boundary, pokes slightly across, and turns back."""
    engine = _make_engine()
    # Base H on 1280x720 is 0.018 * 720 = 12.96 px -> threshold is y = 372.96
    # Person crosses y=360 up to y=368 (+8px < H) and turns around back to y=300
    ys = [300, 330, 350, 359, 365, 368, 363, 352, 330, 300]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(4, idx, 600.0, float(y))])

    assert engine.total_in == 0
    assert engine.total_out == 0


def test_loitering_boundary_jitter_neither_false_counts_nor_double_counts() -> None:
    """PDF Section 04: Avoid repeated counts when a person remains near the boundary."""
    engine = _make_engine()
    # Cross cleanly IN to y=385, then hover/jitter around the doorway line y=354..370
    ys = [310, 340, 362, 382, 385, 371, 364, 356, 362, 358, 366, 375, 382]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(5, idx, 600.0, float(y))])

    assert engine.total_in == 1
    assert engine.total_out == 0


def test_bypassing_outside_finite_line_endpoints_not_counted() -> None:
    """Walking across y=360 in an adjacent corridor (x=150 < 300) must produce 0 counts."""
    engine = _make_engine()
    ys = [300, 330, 355, 365, 390, 420]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(8, idx, 150.0, float(y))])

    assert engine.total_in == 0
    assert engine.total_out == 0


def test_u_path_walk_around_gate_endpoint_not_counted() -> None:
    """Failure Scenario 2 regression: curving around endpoint A=(300,360) outside gate must NOT count."""
    engine = _make_engine()
    trajectory = [
        (350.0, 330.0),
        (270.0, 345.0),
        (240.0, 360.0),  # crosses y=360 at x=240 (outside [300, 900]!)
        (270.0, 375.0),
        (450.0, 395.0),
    ]
    for idx, (x, y) in enumerate(trajectory):
        engine.process_frame(idx, [_track(9, idx, x, y)])

    assert engine.total_in == 0
    assert engine.total_out == 0


def test_diagonal_crossing_near_gate_post_is_counted() -> None:
    """Failure Scenario 2 regression: approaching diagonally from x<300 and crossing inside gate at x=325 counts."""
    engine = _make_engine()
    trajectory = [
        (240.0, 330.0),
        (295.0, 352.0),
        (345.0, 368.0),  # crosses y=360 at x=320 (inside [300, 900]!)
        (400.0, 390.0),
    ]
    for idx, (x, y) in enumerate(trajectory):
        engine.process_frame(idx, [_track(10, idx, x, y)])

    assert engine.total_in == 1
    assert engine.total_out == 0


def test_simultaneous_bidirectional_crossings() -> None:
    """Two people crossing in opposite directions on the exact same frames."""
    engine = _make_engine()
    in_ys = [310, 335, 355, 368, 385, 410]
    out_ys = [410, 385, 368, 355, 335, 310]
    for idx in range(len(in_ys)):
        engine.process_frame(
            idx,
            [
                _track(101, idx, 450.0, float(in_ys[idx])),
                _track(202, idx, 750.0, float(out_ys[idx])),
            ],
        )

    assert engine.total_in == 1
    assert engine.total_out == 1


def test_temporary_occlusion_gap_across_boundary_still_counts() -> None:
    """Track disappears for 18 frames (~0.6s occlusion) right over the doorway and reappears inside."""
    engine = _make_engine()
    engine.process_frame(0, [_track(12, 0, 600.0, 320.0)])
    engine.process_frame(1, [_track(12, 1, 600.0, 342.0)])
    # Frames 2..19: person occluded at doorway (empty detections)
    for f in range(2, 20):
        engine.process_frame(f, [])
    # Frame 20..21: tracker re-associates ID 12 past the doorway
    engine.process_frame(20, [_track(12, 20, 605.0, 385.0)])
    engine.process_frame(21, [_track(12, 21, 608.0, 405.0)])

    assert engine.total_in == 1
    assert engine.total_out == 0


def test_fast_single_frame_sprint_crossing() -> None:
    """Fast runner jumps from y=325 straight to y=405 in 1 frame."""
    engine = _make_engine()
    engine.process_frame(0, [_track(15, 0, 600.0, 325.0)])
    engine.process_frame(1, [_track(15, 1, 600.0, 405.0)])

    assert engine.total_in == 1
    assert engine.total_out == 0


def test_mid_threshold_spawn_at_t0_crossing_gate_counts() -> None:
    """Failure Scenario 3 regression: clip starts with walker already inside buffer at y=354 (-6px)."""
    engine = _make_engine()
    ys = [354.0, 358.0, 364.0, 375.0, 392.0]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(20, idx, 600.0, y)])

    assert engine.total_in == 1
    assert engine.total_out == 0


def test_near_border_line_placement_auto_clamps_hysteresis() -> None:
    """Line placed 12px from bottom border (y=708 in 720p) still confirms exiting walkers at y=716."""
    near_bottom = CountingBoundary(p1=Point(200.0, 708.0), p2=Point(1000.0, 708.0), direction_sign=1)
    engine = _make_engine(boundary=near_bottom)
    ys = [670.0, 692.0, 705.0, 712.0, 716.0]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(30, idx, 600.0, y)])

    assert engine.total_in == 1


def test_exact_zero_spawn_on_line_counts() -> None:
    """QA [MEDIUM-04] regression: walker spawning at exact d=0.0 (y=360.0) and walking IN counts."""
    engine = _make_engine()
    ys = [360.0, 366.0, 376.0, 392.0]
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(25, idx, 600.0, y)])

    assert engine.total_in == 1
    assert engine.total_out == 0


def test_partial_leg_occlusion_bbox_shrink_does_not_false_bounce() -> None:
    """
    Real-footage regression (Pedestrian flow_ bottlenecks): person standing just inside gate
    (y_anchor=378 > 360) has their lower legs occluded for 3 frames, shrinking bbox height
    from 140px to 75px while head y_min=259 stays fixed. Must NOT fire phantom OUT/IN bounce!
    """
    engine = _make_engine()
    full_box = BoundingBox(580.0, 259.0, 620.0, 399.0)  # h=140, anchor_y = 259 + 119 = 378 (+18px)
    occluded_legs_box = BoundingBox(580.0, 259.0, 620.0, 334.0)  # h=75, raw anchor_y = 322.75 (-37px!)

    for f in range(4):
        engine.process_frame(f, [TrackedObject(track_id=99, bbox=full_box, confidence=0.9, frame_index=f)])
    for f in range(4, 7):
        engine.process_frame(f, [TrackedObject(track_id=99, bbox=occluded_legs_box, confidence=0.7, frame_index=f)])
    for f in range(7, 10):
        engine.process_frame(f, [TrackedObject(track_id=99, bbox=full_box, confidence=0.9, frame_index=f)])

    assert engine.total_in == 0
    assert engine.total_out == 0


def test_doorway_vanish_after_crossing_confirms_crossing() -> None:
    """
    When A->B is placed directly across a physical doorway, a person walking through the door
    crosses d=0 (to d=+7px < H) and immediately vanishes behind the wall/doorframe.
    After vanish_confirm_frames without turning back, the crossing must confirm (1 IN).
    """
    engine = _make_engine()
    ys = [300.0, 325.0, 345.0, 356.0, 367.0]  # crosses y=360 to +7px, then disappears behind door
    for idx, y in enumerate(ys):
        engine.process_frame(idx, [_track(40, idx, 600.0, y)])
    # Empty frames after vanishing through doorway
    for idx in range(len(ys), len(ys) + 20):
        engine.process_frame(idx, [])

    assert engine.total_in == 1
    assert engine.total_out == 0


def test_short_degenerate_boundary_raises_value_error() -> None:
    bad = CountingBoundary(p1=Point(100.0, 100.0), p2=Point(103.0, 102.0), direction_sign=1)
    with pytest.raises(ValueError, match="too short"):
        _make_engine(boundary=bad)
