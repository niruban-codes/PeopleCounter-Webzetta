from __future__ import annotations

from dataclasses import dataclass

from app.domain.geometry import (
    MIN_BOUNDARY_LENGTH_PX,
    boundary_length,
    compute_adaptive_hysteresis,
    compute_gate_intersection,
    longitudinal_projection_ratio,
    signed_orthogonal_distance,
)
from app.domain.models import (
    CountingBoundary,
    CountingSummary,
    CrossingDirection,
    CrossingEvent,
    FrameCountSnapshot,
    Point,
    TrackCrossingState,
    TrackedObject,
)


@dataclass(slots=True)
class _PerTrackContext:
    state: TrackCrossingState
    spawn_d: float
    extreme_origin_d: float
    ema_height: float = 0.0
    last_nonzero_point: Point | None = None
    last_nonzero_d: float = 0.0
    last_seen_frame: int = 0
    pending_cross_frame: int | None = None
    pending_cross_point: Point | None = None
    last_event_direction: CrossingDirection | None = None
    last_event_frame: int = -10_000


class CountingEngine:
    """
    Decoupled, pure-Python Bidirectional Crossing Engine.

    Key properties:
    1. Piecewise segment-gate intersection: checks consecutive trajectory steps P(t-1) -> P(t)
       against finite segment p1 -> p2, rejecting walk-arounds outside the doorway endpoints.
    2. Spatial hysteresis deadband [-H_neg, +H_pos]: absorbs bounding-box jitter on the boundary
       and rejects approach-and-turn-back movements without false counts.
    3. Per-track FSM with post-confirmation re-arming: once a crossing is confirmed, the track
       immediately arms on the destination side—preventing duplicate counts while allowing a
       person who enters and later exits to generate 1 IN and 1 OUT event (REQ-06).
    4. Mid-threshold spawn handling (UNARMED_BUFFER): counts walkers already inside the doorway
       buffer at t=0 provided they cross the finite gate and achieve >= 1.35*H depth & >= 1.8*H
       orthogonal displacement (armed tracks require >= 1.4*H displacement).
    """

    def __init__(
        self,
        boundary: CountingBoundary,
        frame_width: int,
        frame_height: int,
        fps: float,
        anchor_vertical_ratio: float = 0.85,
        hysteresis_ratio: float = 0.022,
        min_hysteresis_px: float = 10.0,
        gate_margin_ratio: float = 0.04,
        cooldown_seconds: float = 0.40,
        max_track_gap_seconds: float = 2.0,
    ) -> None:
        if boundary_length(boundary) < MIN_BOUNDARY_LENGTH_PX:
            raise ValueError("Counting boundary line is too short.")
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")
        if fps <= 0:
            raise ValueError("FPS must be positive.")

        self.boundary = boundary
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        self.anchor_vertical_ratio = anchor_vertical_ratio
        self.gate_margin_ratio = gate_margin_ratio
        self.same_dir_cooldown_frames = max(3, int(round(cooldown_seconds * fps)))
        self.max_track_gap_frames = max(10, int(round(max_track_gap_seconds * fps)))

        self.base_h, self.h_pos, self.h_neg = compute_adaptive_hysteresis(
            boundary=boundary,
            frame_width=frame_width,
            frame_height=frame_height,
            base_ratio=hysteresis_ratio,
            min_px=min_hysteresis_px,
        )
        # Pixel-aware endpoint tolerance (~18px on narrow doorways, >=4% on wide lines)
        b_len = boundary_length(boundary)
        self.effective_gate_margin = max(gate_margin_ratio, min(0.18, 18.0 / max(1.0, b_len)))
        self.vanish_confirm_frames = max(4, int(round(0.45 * fps)))

        self._tracks: dict[int, _PerTrackContext] = {}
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
        """Reset all counters, events, and per-track states (REQ-05)."""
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
        """Advance state machine by one video frame and return cumulative + frame events."""
        self._frames_processed = max(self._frames_processed, frame_index + 1)
        timestamp_sec = round(frame_index / self.fps, 4)
        frame_events: list[CrossingEvent] = []

        # Confirm PENDING tracks that vanished cleanly through a physical doorway, and expire stale tracks
        stale_ids: list[int] = []
        for tid, ctx in list(self._tracks.items()):
            gap = frame_index - ctx.last_seen_frame
            if gap >= self.vanish_confirm_frames and ctx.state in (
                TrackCrossingState.PENDING_IN,
                TrackCrossingState.PENDING_OUT,
            ):
                vanish_evt = self._try_confirm_vanished_pending(tid, ctx)
                if vanish_evt is not None:
                    frame_events.append(vanish_evt)
            if gap > self.max_track_gap_frames:
                stale_ids.append(tid)
        for tid in stale_ids:
            self._tracks.pop(tid, None)

        for obj in tracked_objects:
            ctx = self._tracks.get(obj.track_id)
            anchor = self._compute_stabilized_anchor(ctx, obj.bbox)
            d_curr = signed_orthogonal_distance(anchor, self.boundary)
            evt = self._update_track(
                track_id=obj.track_id,
                frame_index=frame_index,
                anchor=anchor,
                bbox_height=obj.bbox.height,
                d_curr=d_curr,
            )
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
        """Confirm any pending doorway crossings whose track exited the frame right before clip end."""
        final_events: list[CrossingEvent] = []
        for tid, ctx in list(self._tracks.items()):
            if ctx.state in (TrackCrossingState.PENDING_IN, TrackCrossingState.PENDING_OUT):
                evt = self._try_confirm_vanished_pending(tid, ctx)
                if evt is not None:
                    final_events.append(evt)
        return final_events

    def _try_confirm_vanished_pending(
        self,
        track_id: int,
        ctx: _PerTrackContext,
    ) -> CrossingEvent | None:
        """
        When A->B is placed directly across a physical doorway, a person often disappears
        behind the wall/doorframe after crossing d=0 before traveling a full +H pixels.
        Confirm if they originated cleanly outside the gate, crossed A->B, and vanished on
        the destination side (never turning back).
        """
        if ctx.last_nonzero_point is None:
            return None
        if ctx.state == TrackCrossingState.PENDING_IN and ctx.last_nonzero_d > 0.0:
            disp = ctx.last_nonzero_d - ctx.extreme_origin_d
            if abs(ctx.extreme_origin_d) >= self.h_neg and disp >= 1.1 * self.h_pos:
                return self._emit_event(
                    ctx,
                    track_id,
                    CrossingDirection.IN,
                    ctx.last_seen_frame,
                    ctx.last_nonzero_point,
                    ctx.last_nonzero_d,
                )
        elif ctx.state == TrackCrossingState.PENDING_OUT and ctx.last_nonzero_d < 0.0:
            disp = ctx.extreme_origin_d - ctx.last_nonzero_d
            if abs(ctx.extreme_origin_d) >= self.h_pos and disp >= 1.1 * self.h_neg:
                return self._emit_event(
                    ctx,
                    track_id,
                    CrossingDirection.OUT,
                    ctx.last_seen_frame,
                    ctx.last_nonzero_point,
                    ctx.last_nonzero_d,
                )
        return None

    def summary(self) -> CountingSummary:
        return CountingSummary(
            total_in=self._total_in,
            total_out=self._total_out,
            events=list(self._events),
            hysteresis_px=round(self.base_h, 2),
            fps=self.fps,
            total_frames=self._frames_processed,
        )

    def _initial_state_for_distance(self, d: float) -> TrackCrossingState:
        if d > self.h_pos:
            return TrackCrossingState.ARMED_POS
        if d < -self.h_neg:
            return TrackCrossingState.ARMED_NEG
        return TrackCrossingState.UNARMED_BUFFER

    def _compute_stabilized_anchor(
        self,
        ctx: _PerTrackContext | None,
        bbox,
    ) -> Point:
        """
        Compute lower-body ground-plane anchor while stabilizing against abrupt leg-occlusion
        bounding-box shrinkage in crowds (where y_min head stays stable but y_max snaps up).
        """
        raw_h = bbox.height
        if ctx is None or ctx.ema_height <= 0.0:
            eff_h = raw_h
        else:
            near_bottom = bbox.y_max >= (self.frame_height - 8.0)
            if not near_bottom and raw_h < 0.76 * ctx.ema_height:
                eff_h = 0.90 * ctx.ema_height
            else:
                eff_h = raw_h
                ctx.ema_height = 0.75 * ctx.ema_height + 0.25 * raw_h

        cx = 0.5 * (bbox.x_min + bbox.x_max)
        cy = min(float(self.frame_height), bbox.y_min + self.anchor_vertical_ratio * eff_h)
        return Point(cx, cy)

    def _emit_event(
        self,
        ctx: _PerTrackContext,
        track_id: int,
        direction: CrossingDirection,
        confirm_frame: int,
        fallback_point: Point,
        d_curr: float,
    ) -> CrossingEvent | None:
        # Guard against physically impossible <0.4s bounce/duplicate crossings on the same track
        if (confirm_frame - ctx.last_event_frame) < self.same_dir_cooldown_frames:
            return None

        cross_pt = ctx.pending_cross_point if ctx.pending_cross_point is not None else fallback_point
        # Timestamp at confirmation frame so video HUD and timeline counter update together monotonically
        event_frame = confirm_frame
        event = CrossingEvent(
            event_id=len(self._events) + 1,
            track_id=track_id,
            direction=direction,
            frame_index=event_frame,
            timestamp_sec=round(event_frame / self.fps, 4),
            crossing_point=cross_pt,
        )
        self._events.append(event)
        if direction == CrossingDirection.IN:
            self._total_in += 1
            ctx.state = TrackCrossingState.ARMED_POS
        else:
            self._total_out += 1
            ctx.state = TrackCrossingState.ARMED_NEG

        ctx.extreme_origin_d = d_curr
        ctx.pending_cross_frame = None
        ctx.pending_cross_point = None
        ctx.last_event_direction = direction
        ctx.last_event_frame = confirm_frame
        return event

    def _update_track(
        self,
        track_id: int,
        frame_index: int,
        anchor: Point,
        bbox_height: float,
        d_curr: float,
    ) -> CrossingEvent | None:
        ctx = self._tracks.get(track_id)
        if ctx is None:
            init_state = self._initial_state_for_distance(d_curr)
            ctx = _PerTrackContext(
                state=init_state,
                spawn_d=d_curr,
                extreme_origin_d=d_curr,
                ema_height=bbox_height,
                last_nonzero_point=anchor if abs(d_curr) > 1e-6 else None,
                last_nonzero_d=d_curr if abs(d_curr) > 1e-6 else 0.0,
                last_seen_frame=frame_index,
            )
            self._tracks[track_id] = ctx
            return None

        ctx.last_seen_frame = frame_index

        # Detect piecewise zero-line crossing since last non-zero signed observation
        crossed_pos = False
        crossed_neg = False
        within_gate = False
        cross_pt: Point | None = None

        if abs(d_curr) > 1e-6 and ctx.last_nonzero_point is not None and abs(ctx.last_nonzero_d) > 1e-6:
            if ctx.last_nonzero_d < 0.0 < d_curr:
                crossed_pos = True
                within_gate, cross_pt, _ = compute_gate_intersection(
                    ctx.last_nonzero_point,
                    ctx.last_nonzero_d,
                    anchor,
                    d_curr,
                    self.boundary,
                    self.effective_gate_margin,
                )
            elif ctx.last_nonzero_d > 0.0 > d_curr:
                crossed_neg = True
                within_gate, cross_pt, _ = compute_gate_intersection(
                    ctx.last_nonzero_point,
                    ctx.last_nonzero_d,
                    anchor,
                    d_curr,
                    self.boundary,
                    self.effective_gate_margin,
                )

        if abs(d_curr) > 1e-6:
            ctx.last_nonzero_point = anchor
            ctx.last_nonzero_d = d_curr

        event: CrossingEvent | None = None
        min_disp_in = 1.4 * self.h_pos
        min_disp_out = 1.4 * self.h_neg

        if ctx.state == TrackCrossingState.UNARMED_BUFFER:
            # Handle exact-zero spawn (d == 0.0 on frame 0) moving away from the finite gate
            if abs(ctx.spawn_d) <= 1e-6 and ctx.pending_cross_frame is None and abs(d_curr) > 1e-6:
                s_proj = longitudinal_projection_ratio(anchor, self.boundary)
                if (-self.effective_gate_margin) <= s_proj <= (1.0 + self.effective_gate_margin):
                    ctx.pending_cross_frame = frame_index
                    ctx.pending_cross_point = anchor

            # Record first valid finite-gate crossing if walker started inside [-H_neg, +H_pos]
            if (crossed_pos or crossed_neg) and within_gate:
                ctx.pending_cross_frame = frame_index
                ctx.pending_cross_point = cross_pt
            elif (crossed_pos or crossed_neg) and not within_gate:
                ctx.pending_cross_frame = None
                ctx.pending_cross_point = None

            going_in = ctx.spawn_d < -1e-6 or (abs(ctx.spawn_d) <= 1e-6 and d_curr > 0.0)
            going_out = ctx.spawn_d > 1e-6 or (abs(ctx.spawn_d) <= 1e-6 and d_curr < 0.0)

            if ctx.pending_cross_frame is not None and going_in:
                if crossed_neg or d_curr < -self.h_neg:
                    ctx.state = TrackCrossingState.ARMED_NEG
                    ctx.extreme_origin_d = d_curr
                    ctx.pending_cross_frame = None
                    ctx.pending_cross_point = None
                elif d_curr >= 1.35 * self.h_pos and (d_curr - ctx.spawn_d) >= 1.8 * self.h_pos:
                    event = self._emit_event(ctx, track_id, CrossingDirection.IN, frame_index, anchor, d_curr)
            elif ctx.pending_cross_frame is not None and going_out:
                if crossed_pos or d_curr > self.h_pos:
                    ctx.state = TrackCrossingState.ARMED_POS
                    ctx.extreme_origin_d = d_curr
                    ctx.pending_cross_frame = None
                    ctx.pending_cross_point = None
                elif abs(d_curr) >= 1.35 * self.h_neg and (ctx.spawn_d - d_curr) >= 1.8 * self.h_neg:
                    event = self._emit_event(ctx, track_id, CrossingDirection.OUT, frame_index, anchor, d_curr)
            elif d_curr > self.h_pos:
                ctx.state = TrackCrossingState.ARMED_POS
                ctx.extreme_origin_d = d_curr
            elif d_curr < -self.h_neg:
                ctx.state = TrackCrossingState.ARMED_NEG
                ctx.extreme_origin_d = d_curr

        elif ctx.state == TrackCrossingState.ARMED_NEG:
            if d_curr < ctx.extreme_origin_d:
                ctx.extreme_origin_d = d_curr
            if crossed_pos and within_gate:
                ctx.state = TrackCrossingState.PENDING_IN
                ctx.pending_cross_frame = frame_index
                ctx.pending_cross_point = cross_pt
                # Fast mover may cross gate and exceed +H_pos in the exact same step
                if d_curr > self.h_pos and (d_curr - ctx.extreme_origin_d) >= min_disp_in:
                    event = self._emit_event(ctx, track_id, CrossingDirection.IN, frame_index, anchor, d_curr)
            elif d_curr > self.h_pos and not within_gate:
                # Walked around the finite gate outside endpoints A..B onto the + side: re-arm without counting
                ctx.state = TrackCrossingState.ARMED_POS
                ctx.extreme_origin_d = d_curr

        elif ctx.state == TrackCrossingState.PENDING_IN:
            if crossed_neg or d_curr < -self.h_neg:
                # Stepped back across d=0 or retreated into origin side -> turn-back cancelled
                ctx.state = TrackCrossingState.ARMED_NEG
                ctx.extreme_origin_d = min(ctx.extreme_origin_d, d_curr)
                ctx.pending_cross_frame = None
                ctx.pending_cross_point = None
            elif d_curr > self.h_pos and (d_curr - ctx.extreme_origin_d) >= min_disp_in:
                event = self._emit_event(ctx, track_id, CrossingDirection.IN, frame_index, anchor, d_curr)

        elif ctx.state == TrackCrossingState.ARMED_POS:
            if d_curr > ctx.extreme_origin_d:
                ctx.extreme_origin_d = d_curr
            if crossed_neg and within_gate:
                ctx.state = TrackCrossingState.PENDING_OUT
                ctx.pending_cross_frame = frame_index
                ctx.pending_cross_point = cross_pt
                # Fast mover may cross gate and exceed -H_neg in the exact same step
                if d_curr < -self.h_neg and (ctx.extreme_origin_d - d_curr) >= min_disp_out:
                    event = self._emit_event(ctx, track_id, CrossingDirection.OUT, frame_index, anchor, d_curr)
            elif d_curr < -self.h_neg and not within_gate:
                # Walked around the finite gate outside endpoints A..B onto the - side: re-arm without counting
                ctx.state = TrackCrossingState.ARMED_NEG
                ctx.extreme_origin_d = d_curr

        elif ctx.state == TrackCrossingState.PENDING_OUT:
            if crossed_pos or d_curr > self.h_pos:
                # Stepped back across d=0 or retreated into origin side -> turn-back cancelled
                ctx.state = TrackCrossingState.ARMED_POS
                ctx.extreme_origin_d = max(ctx.extreme_origin_d, d_curr)
                ctx.pending_cross_frame = None
                ctx.pending_cross_point = None
            elif d_curr < -self.h_neg and (ctx.extreme_origin_d - d_curr) >= min_disp_out:
                event = self._emit_event(ctx, track_id, CrossingDirection.OUT, frame_index, anchor, d_curr)

        return event
