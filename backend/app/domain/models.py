from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class CrossingDirection(StrEnum):
    IN = "IN"
    OUT = "OUT"


class BoundaryMode(StrEnum):
    LINE = "LINE"
    ZONE = "ZONE"


class AnchorMode(StrEnum):
    CENTER = "CENTER"
    FEET = "FEET"

    @property
    def vertical_ratio(self) -> float:
        return 0.50 if self == AnchorMode.CENTER else 0.85


class TrackCrossingState(StrEnum):
    UNARMED_BUFFER = "UNARMED_BUFFER"
    ARMED_NEG = "ARMED_NEG"
    ARMED_POS = "ARMED_POS"
    PENDING_IN = "PENDING_IN"
    PENDING_OUT = "PENDING_OUT"


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)

    def anchor_point(self, vertical_ratio: float = 0.85) -> Point:
        """
        Stateless lower-body reference point.
        Approximates ground-plane foot position while avoiding extreme bottom-edge jitter.
        """
        cx = 0.5 * (self.x_min + self.x_max)
        cy = self.y_min + vertical_ratio * (self.y_max - self.y_min)
        return Point(cx, cy)


@dataclass(frozen=True, slots=True)
class TrackedObject:
    track_id: int
    bbox: BoundingBox
    confidence: float
    frame_index: int
    origin_bbox: BoundingBox | None = None


@dataclass(frozen=True, slots=True)
class CountingBoundary:
    """
    Finite counting line segment p1 -> p2 with an explicit entry ('IN') normal orientation.
    direction_sign = +1 means unit normal (-ty, tx) points toward 'IN'.
    direction_sign = -1 flips the 'IN' normal to (ty, -tx).
    """

    p1: Point
    p2: Point
    direction_sign: int = 1

    def __post_init__(self) -> None:
        if self.direction_sign not in (1, -1):
            raise ValueError("direction_sign must be +1 or -1.")


@dataclass(frozen=True, slots=True)
class CountingZone:
    """
    4-corner adjustable quadrilateral counting zone (P1, P2, P3, P4 in perimeter order).
    Edge P1->P2 is the default 'back/top' edge and P4->P3 is the 'front/bottom' edge.
    direction_sign = +1 means moving from P1-P2 toward P4-P3 counts as 'IN' (reverse = 'OUT').
    If direction_angle_deg is provided (0..360 in screen degrees, 0=right, 90=down), it explicitly
    defines the 'IN' axis vector regardless of corner placement order.
    """

    corners: tuple[Point, Point, Point, Point]
    direction_sign: int = 1
    direction_angle_deg: float | None = None

    def __post_init__(self) -> None:
        if len(self.corners) != 4:
            raise ValueError("CountingZone requires exactly 4 corner points.")
        if self.direction_sign not in (1, -1):
            raise ValueError("direction_sign must be +1 or -1.")


@dataclass(frozen=True, slots=True)
class CrossingEvent:
    event_id: int
    track_id: int
    direction: CrossingDirection
    frame_index: int
    timestamp_sec: float
    crossing_point: Point


@dataclass(slots=True)
class FrameCountSnapshot:
    frame_index: int
    timestamp_sec: float
    cumulative_in: int
    cumulative_out: int
    active_tracks: list[TrackedObject] = field(default_factory=list)
    events_on_frame: list[CrossingEvent] = field(default_factory=list)


@dataclass(slots=True)
class CountingSummary:
    total_in: int
    total_out: int
    events: list[CrossingEvent]
    hysteresis_px: float
    fps: float
    total_frames: int
