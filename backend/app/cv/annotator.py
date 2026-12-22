from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from app.domain.geometry import (
    boundary_midpoint,
    hysteresis_zone_polygon,
    polygon_centroid,
    unit_in_normal,
    zone_in_axis,
)
from app.domain.models import (
    CountingBoundary,
    CountingZone,
    CrossingDirection,
    FrameCountSnapshot,
)

# High-contrast cyber/technical BGR palette for persistent track IDs
TRACK_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 240, 0),  # Electric cyan
    (157, 255, 0),  # Neon emerald
    (255, 130, 180),  # Cyber magenta
    (0, 195, 255),  # Tactical amber
    (255, 190, 60),  # Ice blue
    (115, 70, 255),  # Laser coral
    (100, 255, 180),  # Mint neon
    (230, 120, 255),  # Plasma violet
)


def _blend_roi_polygon(
    canvas: np.ndarray,
    poly: np.ndarray,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a polygon strictly inside its tight bounding ROI (avoids full-frame copy)."""
    h, w = canvas.shape[:2]
    x, y, rw, rh = cv2.boundingRect(poly)
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + rw)
    y1 = min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    overlay = roi.copy()
    shifted = poly - np.array([x0, y0], dtype=np.int32)
    cv2.fillPoly(overlay, [shifted], color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def _blend_roi_rect(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a rectangle strictly inside its ROI."""
    h, w = canvas.shape[:2]
    rx0, ry0 = max(0, x0), max(0, y0)
    rx1, ry1 = min(w, x1), min(h, y1)
    if rx1 <= rx0 or ry1 <= ry0:
        return
    roi = canvas[ry0:ry1, rx0:rx1]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def _draw_corner_brackets(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw tactical computer-vision corner reticle brackets + subtle hairline frame."""
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    corner = max(6, min(18, int(min(bw, bh) * 0.22)))

    # Subtle inner hairline box
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (color[0] // 2, color[1] // 2, color[2] // 2), 1, cv2.LINE_AA)

    # Top-left
    cv2.line(canvas, (x1, y1), (x1 + corner, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + corner), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(canvas, (x2, y1), (x2 - corner, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + corner), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(canvas, (x1, y2), (x1 + corner, y2), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - corner), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(canvas, (x2, y2), (x2 - corner, y2), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - corner), color, thickness, cv2.LINE_AA)


class FrameAnnotator:
    """
    High-performance Cyber/Technical Computer Vision HUD annotator.
    Uses ROI-scoped alpha blending (zero full-frame copies), corner-bracket targeting
    reticles, fading anchor motion trails, laser tripwire + hysteresis zone, and HUD telemetry.
    """

    def __init__(
        self,
        boundary: CountingBoundary | None = None,
        h_pos: float = 0.0,
        h_neg: float = 0.0,
        zone: CountingZone | None = None,
        anchor_vertical_ratio: float = 0.85,
        trail_length: int = 12,
    ) -> None:
        if boundary is None and zone is None:
            raise ValueError("FrameAnnotator requires either boundary or zone.")
        self.boundary = boundary
        self.zone = zone
        self.h_pos = h_pos
        self.h_neg = h_neg
        self.anchor_vertical_ratio = anchor_vertical_ratio
        self.trail_length = trail_length
        self._flash_frames_remaining = 0
        self._flash_direction: CrossingDirection | None = None
        self._trails: dict[int, deque[tuple[int, int]]] = {}

        if zone is not None:
            self._np_poly = np.array([[int(round(p.x)), int(round(p.y))] for p in zone.corners], dtype=np.int32)
            self._p1_i = None
            self._p2_i = None
            self._mid = polygon_centroid(zone.corners)
            self._normal = zone_in_axis(zone)
        else:
            assert boundary is not None
            poly_pts = hysteresis_zone_polygon(boundary, self.h_pos, self.h_neg)
            self._np_poly = np.array([[int(round(p.x)), int(round(p.y))] for p in poly_pts], dtype=np.int32)
            self._p1_i = (int(round(boundary.p1.x)), int(round(boundary.p1.y)))
            self._p2_i = (int(round(boundary.p2.x)), int(round(boundary.p2.y)))
            self._mid = boundary_midpoint(boundary)
            self._normal = unit_in_normal(boundary)

    def annotate(self, frame_bgr: np.ndarray, snapshot: FrameCountSnapshot) -> np.ndarray:
        canvas = frame_bgr
        h, w = canvas.shape[:2]
        scale = max(0.50, min(1.15, min(w, h) / 720.0))
        thickness = max(2, int(round(2 * scale)))

        if snapshot.events_on_frame:
            self._flash_frames_remaining = 10
            self._flash_direction = snapshot.events_on_frame[-1].direction

        # 1. Translucent Hysteresis Confirmation Zone (ROI-only blend)
        if self._flash_frames_remaining > 0:
            zone_color = (140, 255, 60) if self._flash_direction == CrossingDirection.IN else (102, 51, 255)
            alpha = 0.34
            self._flash_frames_remaining -= 1
        else:
            zone_color = (240, 210, 0)  # Tactical cyan
            alpha = 0.18

        _blend_roi_polygon(canvas, self._np_poly, zone_color, alpha)
        cv2.polylines(canvas, [self._np_poly], isClosed=True, color=zone_color, thickness=1, lineType=cv2.LINE_AA)

        # 2. Boundary Overlay: either 4-Corner Counting Zone OR Laser Tripwire Line A -> B
        if self.zone is not None:
            cv2.polylines(
                canvas,
                [self._np_poly],
                isClosed=True,
                color=(255, 240, 0),
                thickness=thickness + 1,
                lineType=cv2.LINE_AA,
            )
            for pt in self._np_poly:
                c_pt = (int(pt[0]), int(pt[1]))
                cv2.circle(canvas, c_pt, max(5, int(6 * scale)), (18, 22, 32), -1, cv2.LINE_AA)
                cv2.circle(canvas, c_pt, max(5, int(6 * scale)), (255, 240, 0), 2, cv2.LINE_AA)
        elif self._p1_i is not None and self._p2_i is not None:
            cv2.line(canvas, self._p1_i, self._p2_i, (255, 240, 0), thickness + 1, cv2.LINE_AA)
            cv2.circle(canvas, self._p1_i, max(5, int(6 * scale)), (18, 22, 32), -1, cv2.LINE_AA)
            cv2.circle(canvas, self._p1_i, max(5, int(6 * scale)), (255, 240, 0), 2, cv2.LINE_AA)
            cv2.circle(canvas, self._p2_i, max(5, int(6 * scale)), (18, 22, 32), -1, cv2.LINE_AA)
            cv2.circle(canvas, self._p2_i, max(5, int(6 * scale)), (255, 240, 0), 2, cv2.LINE_AA)

        arrow_len = max(28.0, 40.0 * scale)
        mx, my = int(round(self._mid.x)), int(round(self._mid.y))
        in_tip = (
            int(round(self._mid.x + self._normal.x * arrow_len)),
            int(round(self._mid.y + self._normal.y * arrow_len)),
        )
        out_tip = (
            int(round(self._mid.x - self._normal.x * (arrow_len * 0.72))),
            int(round(self._mid.y - self._normal.y * (arrow_len * 0.72))),
        )
        cv2.arrowedLine(canvas, (mx, my), in_tip, (140, 255, 60), thickness, cv2.LINE_AA, tipLength=0.32)
        cv2.arrowedLine(canvas, (mx, my), out_tip, (102, 51, 255), max(1, thickness - 1), cv2.LINE_AA, tipLength=0.32)

        in_lbl = (
            int(np.clip(in_tip[0] + self._normal.x * 10 - 14, 6, w - 50)),
            int(np.clip(in_tip[1] + self._normal.y * 12 + 5, 18, h - 10)),
        )
        out_lbl = (
            int(np.clip(out_tip[0] - self._normal.x * 10 - 18, 6, w - 56)),
            int(np.clip(out_tip[1] - self._normal.y * 12 + 5, 18, h - 10)),
        )
        self._draw_tag(canvas, "IN", in_lbl, (20, 120, 55), (157, 255, 120), scale * 0.80)
        self._draw_tag(canvas, "OUT", out_lbl, (55, 25, 125), (150, 140, 255), scale * 0.72)

        # 3. Active Track Corner Reticles, Motion Trails, & Technical ID Tags
        active_ids: set[int] = set()
        for obj in snapshot.active_tracks:
            active_ids.add(obj.track_id)
            color = TRACK_PALETTE_BGR[obj.track_id % len(TRACK_PALETTE_BGR)]
            x1 = max(0, min(w - 1, int(round(obj.bbox.x_min))))
            y1 = max(0, min(h - 1, int(round(obj.bbox.y_min))))
            x2 = max(0, min(w - 1, int(round(obj.bbox.x_max))))
            y2 = max(0, min(h - 1, int(round(obj.bbox.y_max))))

            _draw_corner_brackets(canvas, x1, y1, x2, y2, color, thickness)

            anchor = obj.bbox.anchor_point(self.anchor_vertical_ratio)
            ax, ay = int(round(anchor.x)), int(round(anchor.y))
            trail = self._trails.get(obj.track_id)
            if trail is None:
                trail = deque(maxlen=self.trail_length)
                self._trails[obj.track_id] = trail
            trail.append((ax, ay))

            if len(trail) >= 2:
                pts = list(trail)
                for idx in range(1, len(pts)):
                    cv2.line(canvas, pts[idx - 1], pts[idx], color, max(1, int(scale * 1.5)), cv2.LINE_AA)

            # Anchor target crosshair dot
            cv2.circle(canvas, (ax, ay), max(3, int(4 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (ax, ay), max(2, int(2.5 * scale)), color, -1, cv2.LINE_AA)

            conf_pct = int(round(obj.confidence * 100))
            label = f"ID:{obj.track_id:02d} {conf_pct}%"
            tag_y = max(18, y1 - 5)
            self._draw_tag(canvas, label, (max(4, x1), tag_y), (18, 24, 38), color, scale * 0.72)

        # Keep trail dictionary bounded
        if len(self._trails) > 128:
            for tid in list(self._trails.keys()):
                if tid not in active_ids:
                    self._trails.pop(tid, None)

        # 4. Top-Left Cyber Telemetry HUD (ROI-only blend)
        self._draw_hud(canvas, snapshot, scale)
        return canvas

    def _draw_tag(
        self,
        canvas: np.ndarray,
        text: str,
        origin_xy: tuple[int, int],
        bg_color: tuple[int, int, int],
        fg_color: tuple[int, int, int],
        font_scale: float,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        f_scale = max(0.38, font_scale * 0.60)
        f_thick = max(1, int(round(font_scale * 1.4)))
        (tw, th), baseline = cv2.getTextSize(text, font, f_scale, f_thick)
        x, y = origin_xy
        pad_x, pad_y = 5, 3
        tl_x = max(0, x)
        tl_y = max(0, y - th - pad_y * 2)
        br_x = min(canvas.shape[1] - 1, tl_x + tw + pad_x * 2)
        br_y = min(canvas.shape[0] - 1, y + baseline)
        cv2.rectangle(canvas, (tl_x, tl_y), (br_x, br_y), bg_color, -1)
        cv2.rectangle(canvas, (tl_x, tl_y), (br_x, br_y), fg_color, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            text,
            (tl_x + pad_x, br_y - pad_y - baseline // 2),
            font,
            f_scale,
            fg_color,
            f_thick,
            cv2.LINE_AA,
        )

    def _draw_hud(
        self,
        canvas: np.ndarray,
        snapshot: FrameCountSnapshot,
        scale: float,
    ) -> None:
        pad = int(round(12 * scale))
        box_w = int(round(290 * scale))
        box_h = int(round(74 * scale))
        x0, y0 = pad, pad
        x1 = min(canvas.shape[1] - pad, x0 + box_w)
        y1 = min(canvas.shape[0] - pad, y0 + box_h)

        _blend_roi_rect(canvas, x0, y0, x1, y1, (14, 18, 28), 0.82)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (220, 195, 0), 1, cv2.LINE_AA)
        # Left cyber accent bar
        cv2.rectangle(canvas, (x0, y0), (x0 + 3, y1), (255, 240, 0), -1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        big_scale = max(0.48, 0.64 * scale)
        sub_scale = max(0.36, 0.43 * scale)
        thick = max(1, int(round(1.7 * scale)))

        row1_y = y0 + int(round(31 * scale))
        in_x = x0 + int(round(14 * scale))
        out_x = x0 + int(round(145 * scale))

        cv2.putText(
            canvas,
            f"IN: {snapshot.cumulative_in:02d}",
            (in_x, row1_y),
            font,
            big_scale,
            (157, 255, 0),
            thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"OUT: {snapshot.cumulative_out:02d}",
            (out_x, row1_y),
            font,
            big_scale,
            (102, 51, 255),
            thick,
            cv2.LINE_AA,
        )

        row2_y = y0 + int(round(56 * scale))
        trk_n = len(snapshot.active_tracks)
        meta_text = f"TRK:{trk_n:02d} | F:{snapshot.frame_index:04d} | T:{snapshot.timestamp_sec:05.2f}s"
        cv2.putText(
            canvas,
            meta_text,
            (in_x, row2_y),
            font,
            sub_scale,
            (235, 225, 190),
            1,
            cv2.LINE_AA,
        )
