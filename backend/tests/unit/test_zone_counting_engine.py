from __future__ import annotations

import pytest

from app.domain.models import (
    BoundingBox,
    CountingZone,
    CrossingDirection,
    Point,
    TrackedObject,
)
from app.domain.zone_counting_engine import ZoneCountingEngine


def _box_at_center(cx: float, cy: float, w: float = 40.0, h: float = 100.0) -> BoundingBox:
    return BoundingBox(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)


def _track(tid: int, frame: int, cx: float, cy: float) -> TrackedObject:
    return TrackedObject(track_id=tid, bbox=_box_at_center(cx, cy), confidence=0.9, frame_index=frame)


# 4-corner doorway box: x in [1050, 1260], y in [240, 420]
# direction_sign = +1 -> moving from top (y=240) toward bottom (y=420) is IN; bottom -> top is OUT
DOOR_ZONE = CountingZone(
    corners=(
        Point(1050.0, 240.0),
        Point(1260.0, 240.0),
        Point(1260.0, 420.0),
        Point(1050.0, 420.0),
    ),
    direction_sign=1,
)


def test_zone_pass_through_in_and_out() -> None:
    eng = ZoneCountingEngine(DOOR_ZONE, 1280, 720, fps=30.0, anchor_vertical_ratio=0.50)
    # Person 1 walks top (y=180) -> inside (y=320) -> bottom (y=470) => 1 IN
    for i, y in enumerate([180, 220, 280, 340, 400, 460]):
        eng.process_frame(i, [_track(1, i, 1150.0, float(y))])
    # Person 2 walks bottom (y=480) -> inside (y=320) -> top (y=190) => 1 OUT
    for i, y in enumerate([480, 430, 360, 290, 210, 180], start=10):
        eng.process_frame(i, [_track(2, i, 1150.0, float(y))])

    assert eng.total_in == 1
    assert eng.total_out == 1


def test_zone_turn_back_out_same_side_not_counted() -> None:
    eng = ZoneCountingEngine(DOOR_ZONE, 1280, 720, fps=30.0, anchor_vertical_ratio=0.50)
    # Person enters from bottom (lobby y=480), steps inside doorway (y=360), then walks back to lobby (y=490)
    for i, y in enumerate([480, 440, 390, 360, 385, 435, 490]):
        eng.process_frame(i, [_track(3, i, 1150.0, float(y))])

    assert eng.total_in == 0
    assert eng.total_out == 0


def test_zone_doorway_portal_vanish_counts_out() -> None:
    """Person walks from lobby (outside box) into the 4-corner doorway box and disappears out the door."""
    eng = ZoneCountingEngine(DOOR_ZONE, 1280, 720, fps=30.0, anchor_vertical_ratio=0.50)
    pts = [(950, 450), (1010, 410), (1080, 370), (1140, 350), (1190, 340)]
    for i, (x, y) in enumerate(pts):
        eng.process_frame(i, [_track(10, i, float(x), float(y))])
    # Person vanished through door for 15 frames
    for i in range(len(pts), len(pts) + 15):
        eng.process_frame(i, [])

    assert eng.total_in == 0
    assert eng.total_out == 1
    assert eng.events[0].direction == CrossingDirection.OUT


def test_zone_doorway_portal_emergence_counts_in() -> None:
    """Person emerges from inside the 4-corner doorway box out into the lobby (+/IN side)."""
    eng = ZoneCountingEngine(DOOR_ZONE, 1280, 720, fps=30.0, anchor_vertical_ratio=0.50)
    pts = [(1150, 320), (1150, 370), (1150, 435), (1150, 480)]
    for i, (x, y) in enumerate(pts):
        eng.process_frame(i, [_track(11, i, float(x), float(y))])

    assert eng.total_in == 1
    assert eng.total_out == 0


def test_zone_custom_direction_angle_horizontal_entry() -> None:
    """Explicit direction_angle_deg=0.0 (pointing right ->) counts left-to-right entry into angled shop door."""
    angled_door = CountingZone(
        corners=(Point(1106, 720), Point(1242, 313), Point(1268, 522), Point(1171, 720)),
        direction_sign=1,
        direction_angle_deg=0.0,
    )
    eng = ZoneCountingEngine(angled_door, 1280, 720, fps=25.0, anchor_vertical_ratio=0.50)
    # Person walks from sidewalk (left of zone) into angled shop door and vanishes
    for i, (x, y) in enumerate([(1020, 560), (1080, 555), (1140, 550), (1205, 540)]):
        eng.process_frame(i, [_track(50, i, float(x), float(y))])
    for i in range(4, 20):
        eng.process_frame(i, [])

    assert eng.total_in == 1
    assert eng.total_out == 0


def test_zone_static_filter_delayed_emergence_counts_out() -> None:
    """
    When static-fixture filter delays first emission until track moves 12px outside the doorway,
    origin_bbox (inside doorway) must still trigger an immediate OUT emergence event.
    """
    angled_door = CountingZone(
        corners=(Point(1106, 720), Point(1242, 313), Point(1268, 522), Point(1171, 720)),
        direction_sign=1,
        direction_angle_deg=0.0,
    )
    eng = ZoneCountingEngine(angled_door, 1280, 720, fps=25.0, anchor_vertical_ratio=0.50)
    origin_in_door = _box_at_center(1165.0, 660.0, w=80.0, h=120.0)
    first_emitted_outside = TrackedObject(
        track_id=98,
        bbox=_box_at_center(1090.0, 665.0, w=80.0, h=120.0),
        confidence=0.67,
        frame_index=10,
        origin_bbox=origin_in_door,
    )
    eng.process_frame(10, [first_emitted_outside])

    assert eng.total_in == 0
    assert eng.total_out == 1


def test_zone_gradual_multi_frame_emergence_counts_out() -> None:
    """
    A person stepping slowly out of a doorway may clear the polygon edge before
    reaching min_emerge_disp on the very first outside frame. SPAWNED_INSIDE must
    persist across those initial stepping frames until displacement confirms OUT.
    """
    door = CountingZone(
        corners=(Point(1100, 300), Point(1240, 300), Point(1240, 700), Point(1100, 700)),
        direction_angle_deg=0.0,
    )
    eng = ZoneCountingEngine(door, 1280, 720, fps=25.0)
    # Frame 0: spawns touching left edge of doorway (cx=1085, x_max=1145 -> inside)
    eng.process_frame(0, [TrackedObject(105, _box_at_center(1085, 550, w=120, h=200), 0.7, 0)])
    # Frame 1: steps 10px left -> clears doorway edge, disp=10 < min_emerge_disp (14.4px)
    eng.process_frame(1, [TrackedObject(105, _box_at_center(1075, 550, w=40, h=200), 0.7, 1)])
    assert eng.total_out == 0
    # Frame 2: continues walking left to cx=1050 (disp=35 >= 14.4px) -> confirms OUT
    eng.process_frame(2, [TrackedObject(105, _box_at_center(1050, 550, w=40, h=200), 0.7, 2)])
    assert eng.total_in == 0
    assert eng.total_out == 1


def test_zone_too_small_raises_value_error() -> None:
    tiny = CountingZone((Point(0, 0), Point(10, 0), Point(10, 10), Point(0, 10)), direction_sign=1)
    with pytest.raises(ValueError, match="too small"):
        ZoneCountingEngine(tiny, 1280, 720, fps=30.0)
