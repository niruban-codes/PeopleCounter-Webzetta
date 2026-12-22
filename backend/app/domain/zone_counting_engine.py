from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from app.domain.geometry import (
    MIN_ZONE_AREA_PX2,
    point_in_polygon,
    polygon_area,
    polygon_centroid,
    signed_zone_axis_distance,
)
from app.domain.models import (
    CountingSummary,
    CountingZone,
    CrossingDirection,
    CrossingEvent,
    FrameCountSnapshot,
    Point,
    TrackedObject,
)


class _ZoneTrackState(StrEnum):
    OUTSIDE_NEG = "OUTSIDE_NEG"
    OUTSIDE_POS = "OUTSIDE_POS"
    INSIDE_FROM_NEG = "INSIDE_FROM_NEG"
    INSIDE_FROM_POS = "INSIDE_FROM_POS"
    SPAWNED_INSIDE = "SPAWNED_INSIDE"


@dataclass(slots=True)
class _ZoneTrackCtx:
    state: _ZoneTrackState
    last_point: Point
    enter_point: Point
    last_seen_frame: int
    frames_inside: int = 0
    frames_outside_emerge: int = 0
    last_event_frame: int = -10_000


class ZoneCountingEngine:
    """
    Pure-Python 4-Corner Counting Zone Engine.

    Supports both:
    1. Pass-Through Zones (hallways/corridors): entering from one side and exiting the
       opposite side counts 1 IN or 1 OUT; turning back out the same side counts 0.
    2. Doorway Portal Zones (fitting a 4-corner box directly over a doorway opening):
       - Walking from outside into the doorway box and vanishing through the door counts
         1 OUT (if entered from the IN/+ side) or 1 IN (if entered from the OUT/- side).
       - Emerging from inside the doorway box out onto the IN/+ or OUT/- side with
         meaningful displacement counts 1 IN or 1 OUT.
    """

    def __init__(
        self,
        zone: CountingZone,
        frame_width: int,
        frame_height: int,
        fps: float,
        anchor_vertical_ratio: float = 0.50,
        cooldown_seconds: float = 0.50,
        vanish_confirm_seconds: float = 0.40,
        max_track_gap_seconds: float = 2.0,
    ) -> None:
        if polygon_area(zone.corners) < MIN_ZONE_AREA_PX2:
            raise ValueError("Counting zone area is too small. Drag corners wider apart.")
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")
        if fps <= 0:
            raise ValueError("FPS must be positive.")

        self.zone = zone
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        self.anchor_vertical_ratio = anchor_vertical_ratio
        self.cooldown_frames = max(3, int(round(cooldown_seconds * fps)))
        self.vanish_confirm_frames = max(4, int(round(vanish_confirm_seconds * fps)))
        self.max_track_gap_frames = max(10, int(round(max_track_gap_seconds * fps)))
        self.centroid = polygon_centroid(zone.corners)
        self.min_emerge_disp = max(14.0, 0.02 * float(min(frame_width, frame_height)))

        self._tracks: dict[int, _ZoneTrackCtx] = {}
        self._events: list[CrossingEvent] = []
        self._total_in: int = 0
        self._total_out: int = 0
        self._frames_processed: int = 0

    @property
    def total_in(self) -> int:
        return self._total_in

    @property
    def total_out(self) -> int:
        return self._total_out

    @property
    def events(self) -> list[CrossingEvent]:
        return list(self._events)

    def reset(self) -> None:
        self._tracks.clear()
        self._events.clear()
        self._total_in = 0
        self._total_out = 0
        self._frames_processed = 0

    def process_frame(
        self,
        frame_index: int,
        tracked_objects: list[TrackedObject],
    ) -> FrameCountSnapshot:
        self._frames_processed = max(self._frames_processed, frame_index + 1)
        timestamp_sec = round(frame_index / self.fps, 4)
        frame_events: list[CrossingEvent] = []

        # Confirm doorway-portal crossings when a track entered from outside and vanished inside
        stale_ids: list[int] = []
        for tid, ctx in list(self._tracks.items()):
            gap = frame_index - ctx.last_seen_frame
            if gap >= self.vanish_confirm_frames and ctx.state in (
                _ZoneTrackState.INSIDE_FROM_NEG,
                _ZoneTrackState.INSIDE_FROM_POS,
            ):
                evt = self._confirm_vanished_inside(tid, ctx)
                if evt is not None:
                    frame_events.append(evt)
                stale_ids.append(tid)
            elif gap > self.max_track_gap_frames:
                stale_ids.append(tid)
        for tid in stale_ids:
            self._tracks.pop(tid, None)

        for obj in tracked_objects:
            anchor = obj.bbox.anchor_point(self.anchor_vertical_ratio)
            in_zone = self._bbox_touches_zone(obj.bbox, anchor)
            evt = self._update_track(obj.track_id, frame_index, anchor, in_zone, obj.origin_bbox)
            if evt is not None:
                frame_events.append(evt)

        return FrameCountSnapshot(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            cumulative_in=self._total_in,
            cumulative_out=self._total_out,
            active_tracks=list(tracked_objects),
            events_on_frame=frame_events,
        )

    def finalize(self) -> list[CrossingEvent]:
        """Confirm any track that walked from outside into the doorway box right before clip end."""
        final_events: list[CrossingEvent] = []
        for tid, ctx in list(self._tracks.items()):
            if ctx.state in (_ZoneTrackState.INSIDE_FROM_NEG, _ZoneTrackState.INSIDE_FROM_POS):
                evt = self._confirm_vanished_inside(tid, ctx)
                if evt is not None:
                    final_events.append(evt)
        return final_events

    def summary(self) -> CountingSummary:
        return CountingSummary(
            total_in=self._total_in,
            total_out=self._total_out,
            events=list(self._events),
            hysteresis_px=0.0,
            fps=self.fps,
            total_frames=self._frames_processed,
        )

    def _emit_event(
        self,
        ctx: _ZoneTrackCtx,
        track_id: int,
        direction: CrossingDirection,
        frame_index: int,
        point: Point,
        next_state: _ZoneTrackState,
    ) -> CrossingEvent | None:
        if (frame_index - ctx.last_event_frame) < self.cooldown_frames:
            return None
        event = CrossingEvent(
            event_id=len(self._events) + 1,
            track_id=track_id,
            direction=direction,
            frame_index=frame_index,
            timestamp_sec=round(frame_index / self.fps, 4),
            crossing_point=point,
        )
        self._events.append(event)
        if direction == CrossingDirection.IN:
            self._total_in += 1
        else:
            self._total_out += 1
        ctx.state = next_state
        ctx.last_event_frame = frame_index
        return event

    def _confirm_vanished_inside(
        self,
        track_id: int,
        ctx: _ZoneTrackCtx,
    ) -> CrossingEvent | None:
        """Confirm doorway-portal entry when a walker enters the box and disappears through the door."""
        if ctx.frames_inside < 1:
            return None
        if ctx.state == _ZoneTrackState.INSIDE_FROM_POS:
            # Walked from IN/+ side into doorway box and vanished -> OUT
            return self._emit_event(
                ctx,
                track_id,
                CrossingDirection.OUT,
                ctx.last_seen_frame,
                ctx.last_point,
                _ZoneTrackState.OUTSIDE_NEG,
            )
        if ctx.state == _ZoneTrackState.INSIDE_FROM_NEG:
            # Walked from OUT/- side into doorway box and vanished -> IN
            return self._emit_event(
                ctx,
                track_id,
                CrossingDirection.IN,
                ctx.last_seen_frame,
                ctx.last_point,
                _ZoneTrackState.OUTSIDE_POS,
            )
        return None

    def _bbox_touches_zone(self, bbox, anchor: Point) -> bool:
        """3-point horizontal body probe so narrow edge doorways capture emerging/entering bodies."""
        half_w = 0.35 * bbox.width
        return (
            point_in_polygon(anchor, self.zone.corners)
            or point_in_polygon(Point(anchor.x + half_w, anchor.y), self.zone.corners)
            or point_in_polygon(Point(anchor.x - half_w, anchor.y), self.zone.corners)
        )

    def _update_track(
        self,
        track_id: int,
        frame_index: int,
        anchor: Point,
        inside: bool,
        origin_bbox=None,
    ) -> CrossingEvent | None:
        axis_d = signed_zone_axis_distance(anchor, self.zone)

        ctx = self._tracks.get(track_id)
        if ctx is None:
            # If static-fixture filter delayed first emission, check whether true spawn origin was inside the doorway!
            origin_inside = False
            origin_anchor = anchor
            if origin_bbox is not None:
                origin_anchor = origin_bbox.anchor_point(self.anchor_vertical_ratio)
                origin_inside = self._bbox_touches_zone(origin_bbox, origin_anchor)

            if inside or origin_inside:
                init_state = _ZoneTrackState.SPAWNED_INSIDE
            elif axis_d >= 0.0:
                init_state = _ZoneTrackState.OUTSIDE_POS
            else:
                init_state = _ZoneTrackState.OUTSIDE_NEG

            ctx = _ZoneTrackCtx(
                state=init_state,
                last_point=anchor,
                enter_point=origin_anchor if origin_inside else anchor,
                last_seen_frame=frame_index,
                frames_inside=1 if (inside or origin_inside) else 0,
            )
            self._tracks[track_id] = ctx
            # If track spawned inside doorway and already cleared outside on first frame, emit immediately
            if origin_inside and not inside:
                disp = math.hypot(anchor.x - origin_anchor.x, anchor.y - origin_anchor.y)
                if disp >= self.min_emerge_disp:
                    if axis_d >= 0.0:
                        return self._emit_event(
                            ctx, track_id, CrossingDirection.IN, frame_index, anchor, _ZoneTrackState.OUTSIDE_POS
                        )
                    return self._emit_event(
                        ctx, track_id, CrossingDirection.OUT, frame_index, anchor, _ZoneTrackState.OUTSIDE_NEG
                    )
            return None

        ctx.last_seen_frame = frame_index
        ctx.last_point = anchor
        event: CrossingEvent | None = None

        if ctx.state == _ZoneTrackState.OUTSIDE_NEG:
            if inside:
                ctx.state = _ZoneTrackState.INSIDE_FROM_NEG
                ctx.enter_point = anchor
                ctx.frames_inside = 1
        elif ctx.state == _ZoneTrackState.OUTSIDE_POS:
            if inside:
                ctx.state = _ZoneTrackState.INSIDE_FROM_POS
                ctx.enter_point = anchor
                ctx.frames_inside = 1
        elif ctx.state == _ZoneTrackState.INSIDE_FROM_NEG:
            if inside:
                ctx.frames_inside += 1
            elif axis_d >= 0.0:
                # Exited opposite (+/IN) side -> completed pass-through IN crossing
                event = self._emit_event(
                    ctx, track_id, CrossingDirection.IN, frame_index, anchor, _ZoneTrackState.OUTSIDE_POS
                )
            else:
                # Returned to origin (-/OUT) side -> turn-back cancelled (0 counts)
                ctx.state = _ZoneTrackState.OUTSIDE_NEG
                ctx.frames_inside = 0
        elif ctx.state == _ZoneTrackState.INSIDE_FROM_POS:
            if inside:
                ctx.frames_inside += 1
            elif axis_d < 0.0:
                # Exited opposite (-/OUT) side -> completed pass-through OUT crossing
                event = self._emit_event(
                    ctx, track_id, CrossingDirection.OUT, frame_index, anchor, _ZoneTrackState.OUTSIDE_NEG
                )
            else:
                # Returned to origin (+/IN) side -> turn-back cancelled (0 counts)
                ctx.state = _ZoneTrackState.OUTSIDE_POS
                ctx.frames_inside = 0
        elif ctx.state == _ZoneTrackState.SPAWNED_INSIDE:
            if inside:
                ctx.frames_inside += 1
                ctx.frames_outside_emerge = 0
            else:
                disp = math.hypot(anchor.x - ctx.enter_point.x, anchor.y - ctx.enter_point.y)
                if disp >= self.min_emerge_disp:
                    if axis_d >= 0.0:
                        event = self._emit_event(
                            ctx, track_id, CrossingDirection.IN, frame_index, anchor, _ZoneTrackState.OUTSIDE_POS
                        )
                    else:
                        event = self._emit_event(
                            ctx, track_id, CrossingDirection.OUT, frame_index, anchor, _ZoneTrackState.OUTSIDE_NEG
                        )
                else:
                    ctx.frames_outside_emerge += 1
                    if ctx.frames_outside_emerge >= self.vanish_confirm_frames:
                        ctx.state = _ZoneTrackState.OUTSIDE_POS if axis_d >= 0.0 else _ZoneTrackState.OUTSIDE_NEG

        return event
