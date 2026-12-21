from __future__ import annotations

import cv2
import numpy as np

from app.domain.geometry import (
    boundary_midpoint,
    hysteresis_zone_polygon,
    unit_in_normal,
)
from app.domain.models import (
    CountingBoundary,
    CrossingDirection,
    FrameCountSnapshot,
)

# Accessible, high-contrast BGR color palette for individual tracking IDs
TRACK_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (245, 158, 11),  # Sky/Amber-Blue accent
    (129, 185, 16),  # Emerald green
    (246, 92, 139),  # Violet
    (22, 115, 249),  # Bright orange
    (212, 182, 6),  # Cyan
    (153, 72, 236),  # Pink
    (59, 130, 246),  # Warm gold
    (94, 197, 34),  # Mint green
)


class FrameAnnotator:
    """
    Renders bounding boxes, persistent tracking IDs, anchor points, the counting line,
    the spatial hysteresis zone, directional IN/OUT vector, and live HUD counters onto video frames.
    """

    def __init__(
        self,
        boundary: CountingBoundary,
        h_pos: float,
        h_neg: float,
        anchor_vertical_ratio: float = 0.85,
    ) -> None:
        self.boundary = boundary
        self.h_pos = h_pos
        self.h_neg = h_neg
        self.anchor_vertical_ratio = anchor_vertical_ratio
        self._flash_frames_remaining = 0
        self._flash_direction: CrossingDirection | None = None

    def annotate(self, frame_bgr: np.ndarray, snapshot: FrameCountSnapshot) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        scale = max(0.48, min(1.15, min(w, h) / 720.0))
        thickness = max(2, int(round(2 * scale)))

        if snapshot.events_on_frame:
            self._flash_frames_remaining = 10
            self._flash_direction = snapshot.events_on_frame[-1].direction

        # 1. Translucent Hysteresis Confirmation Zone polygon
        poly_pts = hysteresis_zone_polygon(self.boundary, self.h_pos, self.h_neg)
        np_poly = np.array([[int(round(p.x)), int(round(p.y))] for p in poly_pts], dtype=np.int32)
        overlay = canvas.copy()

        if self._flash_frames_remaining > 0:
            zone_color = (94, 197, 34) if self._flash_direction == CrossingDirection.IN else (68, 110, 245)
            alpha = 0.34
            self._flash_frames_remaining -= 1
        else:
            zone_color = (235, 200, 30)  # Gold-cyan zone tint
            alpha = 0.20

        cv2.fillPoly(overlay, [np_poly], zone_color)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
        cv2.polylines(canvas, [np_poly], isClosed=True, color=zone_color, thickness=1, lineType=cv2.LINE_AA)

        # 2. Solid Counting Boundary Line + Endpoints + Directional 'IN' Arrow
        p1_i = (int(round(self.boundary.p1.x)), int(round(self.boundary.p1.y)))
        p2_i = (int(round(self.boundary.p2.x)), int(round(self.boundary.p2.y)))
        line_color = (0, 225, 255)
        cv2.line(canvas, p1_i, p2_i, line_color, thickness + 1, cv2.LINE_AA)
        cv2.circle(canvas, p1_i, max(4, int(5 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, p2_i, max(4, int(5 * scale)), (255, 255, 255), -1, cv2.LINE_AA)

        mid = boundary_midpoint(self.boundary)
        normal = unit_in_normal(self.boundary)
        arrow_len = max(28.0, 42.0 * scale)
        arrow_start = (int(round(mid.x)), int(round(mid.y)))
        arrow_tip = (
            int(round(mid.x + normal.x * arrow_len)),
            int(round(mid.y + normal.y * arrow_len)),
        )
        cv2.arrowedLine(
            canvas,
            arrow_start,
            arrow_tip,
            (80, 235, 100),
            thickness + 1,
            cv2.LINE_AA,
            tipLength=0.3,
        )
        in_label_pos = (
            int(np.clip(arrow_tip[0] + normal.x * 10 - 12, 6, w - 45)),
            int(np.clip(arrow_tip[1] + normal.y * 12 + 5, 18, h - 10)),
        )
        self._draw_pill_label(canvas, "IN", in_label_pos, (34, 160, 64), scale * 0.85)

        # 3. Tracked People Bounding Boxes, ID Pills, and Anchor Dots
        for obj in snapshot.active_tracks:
            color = TRACK_PALETTE_BGR[obj.track_id % len(TRACK_PALETTE_BGR)]
            x1 = int(round(obj.bbox.x_min))
            y1 = int(round(obj.bbox.y_min))
            x2 = int(round(obj.bbox.x_max))
            y2 = int(round(obj.bbox.y_max))

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

            anchor = obj.bbox.anchor_point(self.anchor_vertical_ratio)
            ax, ay = int(round(anchor.x)), int(round(anchor.y))
            cv2.circle(canvas, (ax, ay), max(3, int(4 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (ax, ay), max(2, int(3 * scale)), color, -1, cv2.LINE_AA)

            label = f"ID #{obj.track_id}"
            pill_y = max(20, y1 - 6)
            self._draw_pill_label(canvas, label, (max(4, x1), pill_y), color, scale * 0.82)

        # 4. Burned-in Top-Left Live Count & Timeline HUD
        self._draw_hud(canvas, snapshot, scale)
        return canvas

    def _draw_pill_label(
        self,
        canvas: np.ndarray,
        text: str,
        origin_xy: tuple[int, int],
        bg_color: tuple[int, int, int],
        font_scale: float,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        f_scale = max(0.42, font_scale * 0.65)
        f_thick = max(1, int(round(font_scale * 1.6)))
        (tw, th), baseline = cv2.getTextSize(text, font, f_scale, f_thick)
        x, y = origin_xy
        pad_x, pad_y = 6, 4
        tl = (max(0, x), max(0, y - th - pad_y * 2))
        br = (min(canvas.shape[1] - 1, x + tw + pad_x * 2), min(canvas.shape[0] - 1, y + baseline))
        cv2.rectangle(canvas, tl, br, bg_color, -1, cv2.LINE_AA)
        # Choose dark or white text based on perceived luminance of BGR background
        lum = 0.114 * bg_color[0] + 0.587 * bg_color[1] + 0.299 * bg_color[2]
        fg = (15, 20, 25) if lum > 155 else (250, 252, 255)
        cv2.putText(
            canvas,
            text,
            (tl[0] + pad_x, br[1] - pad_y - baseline // 2),
            font,
            f_scale,
            fg,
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
        box_w = int(round(255 * scale))
        box_h = int(round(76 * scale))
        x0, y0 = pad, pad
        x1, y1 = min(canvas.shape[1] - pad, x0 + box_w), min(canvas.shape[0] - pad, y0 + box_h)

        hud_overlay = canvas.copy()
        cv2.rectangle(hud_overlay, (x0, y0), (x1, y1), (24, 28, 36), -1)
        cv2.addWeighted(hud_overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (75, 85, 105), 1, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_SIMPLEX
        big_scale = max(0.50, 0.68 * scale)
        sub_scale = max(0.38, 0.46 * scale)
        thick = max(1, int(round(1.8 * scale)))

        row1_y = y0 + int(round(32 * scale))
        in_x = x0 + int(round(14 * scale))
        out_x = x0 + int(round(132 * scale))

        cv2.putText(
            canvas,
            f"IN: {snapshot.cumulative_in}",
            (in_x, row1_y),
            font,
            big_scale,
            (110, 235, 125),
            thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"OUT: {snapshot.cumulative_out}",
            (out_x, row1_y),
            font,
            big_scale,
            (100, 145, 255),
            thick,
            cv2.LINE_AA,
        )

        row2_y = y0 + int(round(58 * scale))
        meta_text = f"t={snapshot.timestamp_sec:05.2f}s  |  frame {snapshot.frame_index}"
        cv2.putText(
            canvas,
            meta_text,
            (in_x, row2_y),
            font,
            sub_scale,
            (205, 213, 225),
            1,
            cv2.LINE_AA,
        )
