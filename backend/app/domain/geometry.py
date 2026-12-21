from __future__ import annotations

import math

from app.domain.models import CountingBoundary, Point

MIN_BOUNDARY_LENGTH_PX = 8.0


def boundary_length(boundary: CountingBoundary) -> float:
    return math.hypot(boundary.p2.x - boundary.p1.x, boundary.p2.y - boundary.p1.y)


def unit_tangent(boundary: CountingBoundary) -> Point:
    length = boundary_length(boundary)
    if length < MIN_BOUNDARY_LENGTH_PX:
        raise ValueError(
            f"Counting line is too short ({length:.1f}px). Minimum length is {MIN_BOUNDARY_LENGTH_PX}px."
        )
    return Point(
        (boundary.p2.x - boundary.p1.x) / length,
        (boundary.p2.y - boundary.p1.y) / length,
    )


def unit_in_normal(boundary: CountingBoundary) -> Point:
    """Unit normal vector pointing toward the configured 'IN' (+d) side."""
    t = unit_tangent(boundary)
    sign = float(boundary.direction_sign)
    return Point(sign * (-t.y), sign * t.x)


def boundary_midpoint(boundary: CountingBoundary) -> Point:
    return Point(0.5 * (boundary.p1.x + boundary.p2.x), 0.5 * (boundary.p1.y + boundary.p2.y))


def signed_orthogonal_distance(point: Point, boundary: CountingBoundary) -> float:
    """
    Signed perpendicular distance from point to infinite line passing through boundary.
    d > 0 means the point is on the configured 'IN' side; d < 0 means 'OUT' side.
    """
    n = unit_in_normal(boundary)
    return (point.x - boundary.p1.x) * n.x + (point.y - boundary.p1.y) * n.y


def longitudinal_projection_ratio(point: Point, boundary: CountingBoundary) -> float:
    """Normalized projection s along p1 -> p2 where s=0 at p1 and s=1 at p2."""
    length = boundary_length(boundary)
    t = unit_tangent(boundary)
    proj = (point.x - boundary.p1.x) * t.x + (point.y - boundary.p1.y) * t.y
    return proj / length


def compute_gate_intersection(
    p_start: Point,
    d_start: float,
    p_end: Point,
    d_end: float,
    boundary: CountingBoundary,
    gate_margin_ratio: float = 0.04,
) -> tuple[bool, Point | None, float]:
    """
    Given two anchor positions on strictly opposite sides of the infinite boundary line
    (d_start * d_end < 0), compute the intersection point with d=0 and verify whether it
    falls within the finite gate segment p1 -> p2 (allowing small endpoint tolerance).
    """
    if d_start * d_end >= 0.0:
        return False, None, 0.0

    denom = d_end - d_start
    if abs(denom) <= 1e-9:
        return False, None, 0.0

    alpha = -d_start / denom
    cross_pt = Point(
        p_start.x + alpha * (p_end.x - p_start.x),
        p_start.y + alpha * (p_end.y - p_start.y),
    )
    s = longitudinal_projection_ratio(cross_pt, boundary)
    within_gate = (-gate_margin_ratio) <= s <= (1.0 + gate_margin_ratio)
    return within_gate, cross_pt, s


def ray_distance_to_frame_border(
    origin: Point,
    direction: Point,
    frame_width: int,
    frame_height: int,
) -> float:
    """Distance from origin along unit vector `direction` until hitting [0, W] x [0, H]."""
    candidates: list[float] = []
    if abs(direction.x) > 1e-6:
        tx = ((frame_width if direction.x > 0 else 0.0) - origin.x) / direction.x
        if tx >= 0.0:
            candidates.append(tx)
    if abs(direction.y) > 1e-6:
        ty = ((frame_height if direction.y > 0 else 0.0) - origin.y) / direction.y
        if ty >= 0.0:
            candidates.append(ty)
    return min(candidates) if candidates else float(min(frame_width, frame_height))


def compute_adaptive_hysteresis(
    boundary: CountingBoundary,
    frame_width: int,
    frame_height: int,
    base_ratio: float = 0.022,
    min_px: float = 10.0,
) -> tuple[float, float, float]:
    """
    Compute base hysteresis half-width H and border-clamped (H_pos, H_neg) thresholds
    so boundaries drawn close to a frame border can still confirm crossings before exit.
    """
    base_h = max(min_px, base_ratio * float(min(frame_width, frame_height)))
    mid = boundary_midpoint(boundary)
    n_pos = unit_in_normal(boundary)
    n_neg = Point(-n_pos.x, -n_pos.y)

    dist_pos = ray_distance_to_frame_border(mid, n_pos, frame_width, frame_height)
    dist_neg = ray_distance_to_frame_border(mid, n_neg, frame_width, frame_height)

    h_pos = min(base_h, max(4.0, 0.45 * dist_pos))
    h_neg = min(base_h, max(4.0, 0.45 * dist_neg))
    return base_h, h_pos, h_neg


def hysteresis_zone_polygon(
    boundary: CountingBoundary,
    h_pos: float,
    h_neg: float,
) -> list[Point]:
    """Return 4 vertices [p1+n*h_pos, p2+n*h_pos, p2-n*h_neg, p1-n*h_neg] of the confirmation zone."""
    n = unit_in_normal(boundary)
    return [
        Point(boundary.p1.x + n.x * h_pos, boundary.p1.y + n.y * h_pos),
        Point(boundary.p2.x + n.x * h_pos, boundary.p2.y + n.y * h_pos),
        Point(boundary.p2.x - n.x * h_neg, boundary.p2.y - n.y * h_neg),
        Point(boundary.p1.x - n.x * h_neg, boundary.p1.y - n.y * h_neg),
    ]
