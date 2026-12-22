import React, { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeftRight, BoxSelect, Crosshair, Play, RotateCw, Zap } from "lucide-react";
import type {
  AnchorMode,
  BoundaryMode,
  CountingBoundary,
  CountingZone,
  Point,
  VideoUploadResponse,
} from "../types/contracts";

interface LineConfiguratorProps {
  video: VideoUploadResponse;
  mode: BoundaryMode;
  anchorMode: AnchorMode;
  boundary: CountingBoundary;
  zone: CountingZone;
  hasCachedTrajectories: boolean;
  isProcessing: boolean;
  onChangeMode: (next: BoundaryMode) => void;
  onChangeAnchorMode: (next: AnchorMode) => void;
  onChangeBoundary: (next: CountingBoundary) => void;
  onChangeZone: (next: CountingZone) => void;
  onRunCounting: (useCache: boolean) => void;
}

type DragMode =
  | "p1"
  | "p2"
  | "new-line"
  | "z0"
  | "z1"
  | "z2"
  | "z3"
  | "z-move"
  | "z-angle"
  | null;

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function pointInQuad(pt: Point, corners: [Point, Point, Point, Point]): boolean {
  let inside = false;
  for (let i = 0, j = 3; i < 4; j = i++) {
    const xi = corners[i].x;
    const yi = corners[i].y;
    const xj = corners[j].x;
    const yj = corners[j].y;
    const intersect =
      yi > pt.y !== yj > pt.y &&
      pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function computeZoneInVector(zone: CountingZone): { nx: number; ny: number; deg: number } {
  if (typeof zone.direction_angle_deg === "number") {
    const rad = (zone.direction_angle_deg * Math.PI) / 180;
    return {
      nx: Math.cos(rad),
      ny: Math.sin(rad),
      deg: ((zone.direction_angle_deg % 360) + 360) % 360,
    };
  }
  const [c0, c1, c2, c3] = zone.corners;
  const topMidX = 0.5 * (c0.x + c1.x);
  const topMidY = 0.5 * (c0.y + c1.y);
  const botMidX = 0.5 * (c2.x + c3.x);
  const botMidY = 0.5 * (c2.y + c3.y);
  const adx = botMidX - topMidX;
  const ady = botMidY - topMidY;
  const alen = Math.max(1e-6, Math.hypot(adx, ady));
  const nx = zone.direction_sign * (adx / alen);
  const ny = zone.direction_sign * (ady / alen);
  const deg = ((Math.atan2(ny, nx) * 180) / Math.PI + 360) % 360;
  return { nx, ny, deg };
}

function quadArea(corners: [Point, Point, Point, Point]): number {
  let acc = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    acc += corners[i].x * corners[j].y - corners[j].x * corners[i].y;
  }
  return Math.abs(acc) * 0.5;
}

export const LineConfigurator: React.FC<LineConfiguratorProps> = ({
  video,
  mode,
  anchorMode,
  boundary,
  zone,
  hasCachedTrajectories,
  isProcessing,
  onChangeMode,
  onChangeAnchorMode,
  onChangeBoundary,
  onChangeZone,
  onRunCounting,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const moveStartRef = useRef<{ pt: Point; corners: [Point, Point, Point, Point] } | null>(
    null,
  );
  const [imageLoaded, setImageLoaded] = useState(false);
  const [dragMode, setDragMode] = useState<DragMode>(null);
  const [cursorPt, setCursorPt] = useState<Point | null>(null);
  const [forceFreshInference, setForceFreshInference] = useState(false);

  useEffect(() => {
    setImageLoaded(false);
    const img = new Image();
    img.onload = () => {
      imageRef.current = img;
      setImageLoaded(true);
    };
    img.onerror = () => {
      imageRef.current = null;
      setImageLoaded(false);
    };
    img.src = video.preview_url;
  }, [video.preview_url]);

  const drawOverlay = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imageRef.current;
    if (!canvas || !img || !imageLoaded) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = video.width;
    const h = video.height;
    canvas.width = w;
    canvas.height = h;

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    const scale = Math.max(0.75, Math.min(1.5, Math.min(w, h) / 720));

    const drawHandle = (pt: Point, label: string) => {
      const r = 11 * scale;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fillStyle = "#060b16";
      ctx.fill();
      ctx.lineWidth = 2.5 * scale;
      ctx.strokeStyle = "#00f0ff";
      ctx.stroke();

      ctx.fillStyle = "#e6f4ff";
      ctx.font = `700 ${Math.round(11 * scale)}px "JetBrains Mono", Consolas, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, pt.x, pt.y);
    };

    const drawArrow = (
      sx: number,
      sy: number,
      ex: number,
      ey: number,
      color: string,
      lw: number,
    ) => {
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.stroke();

      const headLen = 12 * scale;
      const angle = Math.atan2(ey - sy, ex - sx);
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(
        ex - headLen * Math.cos(angle - Math.PI / 6),
        ey - headLen * Math.sin(angle - Math.PI / 6),
      );
      ctx.lineTo(
        ex - headLen * Math.cos(angle + Math.PI / 6),
        ey - headLen * Math.sin(angle + Math.PI / 6),
      );
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
    };

    const drawBadge = (
      label: string,
      cx: number,
      cy: number,
      bg: string,
      border: string,
      fg: string,
    ) => {
      ctx.font = `700 ${Math.round(12 * scale)}px "JetBrains Mono", Consolas, monospace`;
      const metrics = ctx.measureText(label);
      const bw = metrics.width + 14 * scale;
      const bh = 22 * scale;
      const bx = clamp(cx - bw / 2, 6, w - bw - 6);
      const by = clamp(cy - bh / 2, 6, h - bh - 6);
      ctx.fillStyle = bg;
      ctx.strokeStyle = border;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = fg;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(label, bx + 7 * scale, by + 15 * scale);
    };

    if (mode === "ZONE") {
      const [c0, c1, c2, c3] = zone.corners;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(c0.x, c0.y);
      ctx.lineTo(c1.x, c1.y);
      ctx.lineTo(c2.x, c2.y);
      ctx.lineTo(c3.x, c3.y);
      ctx.closePath();
      ctx.fillStyle = "rgba(0, 240, 255, 0.20)";
      ctx.fill();
      ctx.strokeStyle = "#00f0ff";
      ctx.lineWidth = 3 * scale;
      ctx.stroke();

      const { nx, ny } = computeZoneInVector(zone);

      const midX = 0.25 * (c0.x + c1.x + c2.x + c3.x);
      const midY = 0.25 * (c0.y + c1.y + c2.y + c3.y);
      const arrowLen = 54 * scale;
      const tipX = midX + nx * arrowLen;
      const tipY = midY + ny * arrowLen;
      const outTipX = midX - nx * (arrowLen * 0.78);
      const outTipY = midY - ny * (arrowLen * 0.78);

      drawArrow(midX, midY, tipX, tipY, "#00ff9d", 3.5 * scale);
      drawArrow(midX, midY, outTipX, outTipY, "#ff3366", 2.5 * scale);

      // Draggable green ring handle on the ENTRY (IN) arrow tip for 360° aiming
      ctx.beginPath();
      ctx.arc(tipX, tipY, 8 * scale, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(0, 255, 157, 0.28)";
      ctx.fill();
      ctx.lineWidth = 2 * scale;
      ctx.strokeStyle = "#00ff9d";
      ctx.stroke();

      drawBadge(
        "ENTRY (IN)",
        tipX + nx * 24 * scale,
        tipY + ny * 24 * scale,
        "rgba(4, 24, 18, 0.92)",
        "#00ff9d",
        "#00ff9d",
      );
      drawBadge(
        "EXIT (OUT)",
        outTipX - nx * 20 * scale,
        outTipY - ny * 20 * scale,
        "rgba(32, 6, 16, 0.92)",
        "#ff3366",
        "#ff7597",
      );

      drawHandle(c0, "1");
      drawHandle(c1, "2");
      drawHandle(c2, "3");
      drawHandle(c3, "4");
      ctx.restore();
      return;
    }

    // LINE mode
    const dx = boundary.p2.x - boundary.p1.x;
    const dy = boundary.p2.y - boundary.p1.y;
    const len = Math.hypot(dx, dy);
    if (len < 4) {
      ctx.save();
      drawHandle(boundary.p1, "A");
      drawHandle(boundary.p2, "B");
      ctx.restore();
      return;
    }

    const tx = dx / len;
    const ty = dy / len;
    const nx = boundary.direction_sign * -ty;
    const ny = boundary.direction_sign * tx;

    const baseH = Math.max(10, 0.022 * Math.min(w, h));
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(boundary.p1.x + nx * baseH, boundary.p1.y + ny * baseH);
    ctx.lineTo(boundary.p2.x + nx * baseH, boundary.p2.y + ny * baseH);
    ctx.lineTo(boundary.p2.x - nx * baseH, boundary.p2.y - ny * baseH);
    ctx.lineTo(boundary.p1.x - nx * baseH, boundary.p1.y - ny * baseH);
    ctx.closePath();
    ctx.fillStyle = "rgba(0, 240, 255, 0.18)";
    ctx.fill();
    ctx.strokeStyle = "rgba(0, 240, 255, 0.65)";
    ctx.lineWidth = Math.max(1.5, w / 640);
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(boundary.p1.x, boundary.p1.y);
    ctx.lineTo(boundary.p2.x, boundary.p2.y);
    ctx.strokeStyle = "#00f0ff";
    ctx.lineWidth = 3.5 * scale;
    ctx.stroke();

    const midX = 0.5 * (boundary.p1.x + boundary.p2.x);
    const midY = 0.5 * (boundary.p1.y + boundary.p2.y);
    const arrowLen = 46 * scale;
    const tipX = midX + nx * arrowLen;
    const tipY = midY + ny * arrowLen;
    const outTipX = midX - nx * (arrowLen * 0.78);
    const outTipY = midY - ny * (arrowLen * 0.78);

    drawArrow(midX, midY, tipX, tipY, "#00ff9d", 3.5 * scale);
    drawArrow(midX, midY, outTipX, outTipY, "#ff3366", 2.5 * scale);
    drawBadge(
      "ENTRY (IN)",
      tipX + nx * 18 * scale,
      tipY + ny * 18 * scale,
      "rgba(4, 24, 18, 0.92)",
      "#00ff9d",
      "#00ff9d",
    );
    drawBadge(
      "EXIT (OUT)",
      outTipX - nx * 18 * scale,
      outTipY - ny * 18 * scale,
      "rgba(32, 6, 16, 0.92)",
      "#ff3366",
      "#ff7597",
    );

    drawHandle(boundary.p1, "A");
    drawHandle(boundary.p2, "B");
    ctx.restore();
  }, [boundary, imageLoaded, mode, video.height, video.width, zone]);

  useEffect(() => {
    drawOverlay();
  }, [drawOverlay]);

  const clientToVideoPoint = (clientX: number, clientY: number): Point => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    const x = clamp(
      Math.round(((clientX - rect.left) / Math.max(1, rect.width)) * video.width),
      0,
      video.width,
    );
    const y = clamp(
      Math.round(((clientY - rect.top) / Math.max(1, rect.height)) * video.height),
      0,
      video.height,
    );
    return { x, y };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isProcessing || !imageLoaded) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = clientToVideoPoint(e.clientX, e.clientY);
    const hitRadius = Math.max(24, Math.min(video.width, video.height) * 0.04);

    if (mode === "ZONE") {
      // Check green ENTRY (IN) arrow tip handle first so user can aim direction 360°
      const scale = Math.max(0.75, Math.min(1.5, Math.min(video.width, video.height) / 720));
      const { nx, ny } = computeZoneInVector(zone);
      const midX = 0.25 * zone.corners.reduce((acc, c) => acc + c.x, 0);
      const midY = 0.25 * zone.corners.reduce((acc, c) => acc + c.y, 0);
      const tipX = midX + nx * 54 * scale;
      const tipY = midY + ny * 54 * scale;
      if (Math.hypot(pt.x - tipX, pt.y - tipY) <= hitRadius) {
        setDragMode("z-angle");
        return;
      }

      const idx = zone.corners.findIndex(
        (c) => Math.hypot(pt.x - c.x, pt.y - c.y) <= hitRadius,
      );
      if (idx === 0) setDragMode("z0");
      else if (idx === 1) setDragMode("z1");
      else if (idx === 2) setDragMode("z2");
      else if (idx === 3) setDragMode("z3");
      else if (pointInQuad(pt, zone.corners)) {
        moveStartRef.current = {
          pt,
          corners: [
            { ...zone.corners[0] },
            { ...zone.corners[1] },
            { ...zone.corners[2] },
            { ...zone.corners[3] },
          ],
        };
        setDragMode("z-move");
      }
      return;
    }

    if (Math.hypot(pt.x - boundary.p1.x, pt.y - boundary.p1.y) <= hitRadius) {
      setDragMode("p1");
    } else if (Math.hypot(pt.x - boundary.p2.x, pt.y - boundary.p2.y) <= hitRadius) {
      setDragMode("p2");
    } else {
      setDragMode("new-line");
      onChangeBoundary({
        ...boundary,
        p1: pt,
        p2: {
          x: clamp(pt.x + 12, 0, video.width),
          y: clamp(pt.y + 12, 0, video.height),
        },
      });
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = clientToVideoPoint(e.clientX, e.clientY);
    setCursorPt(pt);
    if (!dragMode || isProcessing) return;

    if (dragMode === "p1") {
      onChangeBoundary({ ...boundary, p1: pt });
    } else if (dragMode === "p2" || dragMode === "new-line") {
      onChangeBoundary({ ...boundary, p2: pt });
    } else if (
      dragMode === "z0" ||
      dragMode === "z1" ||
      dragMode === "z2" ||
      dragMode === "z3"
    ) {
      const idx = Number(dragMode[1]);
      const nextCorners: [Point, Point, Point, Point] = [
        { ...zone.corners[0] },
        { ...zone.corners[1] },
        { ...zone.corners[2] },
        { ...zone.corners[3] },
      ];
      nextCorners[idx] = pt;
      onChangeZone({ ...zone, corners: nextCorners });
    } else if (dragMode === "z-angle") {
      const midX = 0.25 * zone.corners.reduce((acc, c) => acc + c.x, 0);
      const midY = 0.25 * zone.corners.reduce((acc, c) => acc + c.y, 0);
      const rawDeg = (Math.atan2(pt.y - midY, pt.x - midX) * 180) / Math.PI;
      const normalizedDeg = Math.round(((rawDeg % 360) + 360) % 360);
      onChangeZone({ ...zone, direction_angle_deg: normalizedDeg });
    } else if (dragMode === "z-move" && moveStartRef.current) {
      const dx = pt.x - moveStartRef.current.pt.x;
      const dy = pt.y - moveStartRef.current.pt.y;
      const moved = moveStartRef.current.corners.map((c) => ({
        x: clamp(Math.round(c.x + dx), 0, video.width),
        y: clamp(Math.round(c.y + dy), 0, video.height),
      })) as [Point, Point, Point, Point];
      onChangeZone({ ...zone, corners: moved });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragMode) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      setDragMode(null);
      moveStartRef.current = null;
    }
  };

  const updateLineCoord = (endpoint: "p1" | "p2", axis: "x" | "y", raw: string) => {
    const parsed = Number(raw);
    if (Number.isNaN(parsed)) return;
    const limit = axis === "x" ? video.width : video.height;
    onChangeBoundary({
      ...boundary,
      [endpoint]: { ...boundary[endpoint], [axis]: clamp(Math.round(parsed), 0, limit) },
    });
  };

  const updateZoneCoord = (idx: 0 | 1 | 2 | 3, axis: "x" | "y", raw: string) => {
    const parsed = Number(raw);
    if (Number.isNaN(parsed)) return;
    const limit = axis === "x" ? video.width : video.height;
    const nextCorners: [Point, Point, Point, Point] = [
      { ...zone.corners[0] },
      { ...zone.corners[1] },
      { ...zone.corners[2] },
      { ...zone.corners[3] },
    ];
    nextCorners[idx] = { ...nextCorners[idx], [axis]: clamp(Math.round(parsed), 0, limit) };
    onChangeZone({ ...zone, corners: nextCorners });
  };

  const applyLinePreset = (kind: "horizontal" | "vertical" | "diagonal") => {
    const w = video.width;
    const h = video.height;
    if (kind === "horizontal") {
      onChangeBoundary({
        ...boundary,
        p1: { x: Math.round(w * 0.12), y: Math.round(h * 0.58) },
        p2: { x: Math.round(w * 0.88), y: Math.round(h * 0.58) },
      });
    } else if (kind === "vertical") {
      onChangeBoundary({
        ...boundary,
        p1: { x: Math.round(w * 0.5), y: Math.round(h * 0.12) },
        p2: { x: Math.round(w * 0.5), y: Math.round(h * 0.88) },
      });
    } else {
      onChangeBoundary({
        ...boundary,
        p1: { x: Math.round(w * 0.18), y: Math.round(h * 0.78) },
        p2: { x: Math.round(w * 0.82), y: Math.round(h * 0.28) },
      });
    }
  };

  const applyZonePreset = (kind: "center" | "right-door" | "full-corridor") => {
    const w = video.width;
    const h = video.height;
    if (kind === "right-door") {
      onChangeZone({
        ...zone,
        corners: [
          { x: Math.round(w * 0.82), y: Math.round(h * 0.32) },
          { x: Math.round(w * 0.99), y: Math.round(h * 0.32) },
          { x: Math.round(w * 0.99), y: Math.round(h * 0.62) },
          { x: Math.round(w * 0.82), y: Math.round(h * 0.62) },
        ],
      });
    } else if (kind === "full-corridor") {
      onChangeZone({
        ...zone,
        corners: [
          { x: Math.round(w * 0.12), y: Math.round(h * 0.45) },
          { x: Math.round(w * 0.88), y: Math.round(h * 0.45) },
          { x: Math.round(w * 0.88), y: Math.round(h * 0.68) },
          { x: Math.round(w * 0.12), y: Math.round(h * 0.68) },
        ],
      });
    } else {
      onChangeZone({
        ...zone,
        corners: [
          { x: Math.round(w * 0.32), y: Math.round(h * 0.35) },
          { x: Math.round(w * 0.68), y: Math.round(h * 0.35) },
          { x: Math.round(w * 0.68), y: Math.round(h * 0.72) },
          { x: Math.round(w * 0.32), y: Math.round(h * 0.72) },
        ],
      });
    }
  };

  const canRun =
    mode === "ZONE"
      ? quadArea(zone.corners) >= 400
      : Math.hypot(boundary.p2.x - boundary.p1.x, boundary.p2.y - boundary.p1.y) >= 8;

  return (
    <section className="card configurator-card">
      <div className="card-header-row">
        <div className="section-title">
          {mode === "ZONE" ? (
            <BoxSelect size={18} className="accent-icon" />
          ) : (
            <Crosshair size={18} className="accent-icon" />
          )}
          <h2>2. Counting Boundary &amp; Entry Direction</h2>
        </div>
        <div className="meta-pills">
          <span className="pill">
            {video.width}&times;{video.height}px
          </span>
          <span className="pill">{video.fps.toFixed(1)} FPS</span>
          <span className="pill">{video.duration_sec.toFixed(1)}s</span>
          {video.rotation_degrees > 0 && (
            <span className="pill pill-info">
              Auto-rotated {video.rotation_degrees}&deg; upright
            </span>
          )}
        </div>
      </div>

      <div className="mode-toolbar">
        <div className="segmented-control">
          <button
            type="button"
            className={`seg-btn ${mode === "ZONE" ? "seg-active" : ""}`}
            disabled={isProcessing}
            onClick={() => onChangeMode("ZONE")}
          >
            4-Corner Doorway Zone
          </button>
          <button
            type="button"
            className={`seg-btn ${mode === "LINE" ? "seg-active" : ""}`}
            disabled={isProcessing}
            onClick={() => onChangeMode("LINE")}
          >
            A &rarr; B Tripwire Line
          </button>
        </div>

        <div className="segmented-control">
          <span className="seg-label">Track Point:</span>
          <button
            type="button"
            className={`seg-btn ${anchorMode === "CENTER" ? "seg-active" : ""}`}
            disabled={isProcessing}
            onClick={() => onChangeAnchorMode("CENTER")}
            title="Track middle of person's body (best for doorway boxes)"
          >
            Body Center (50%)
          </button>
          <button
            type="button"
            className={`seg-btn ${anchorMode === "FEET" ? "seg-active" : ""}`}
            disabled={isProcessing}
            onClick={() => onChangeAnchorMode("FEET")}
            title="Track ground-plane feet (best for floor threshold lines)"
          >
            Feet / Floor (85%)
          </button>
        </div>
      </div>

      <div className="direction-explainer">
        {mode === "ZONE" ? (
          <span>
            <strong>4-Corner Zone:</strong> Drag corners <strong>1&ndash;4</strong> to fit the
            doorway, or drag the <strong>green arrow tip</strong> (or click <em>Rotate 90&deg;</em>)
            to aim <span className="dir-legend-in">ENTRY (IN)</span> in any 360&deg; direction.
          </span>
        ) : (
          <span>
            <strong>A &rarr; B Tripwire:</strong> Place across the floor/path. Crossing toward{" "}
            <span className="dir-legend-in">ENTRY (IN)</span> counts <strong>+1 IN</strong>; toward{" "}
            <span className="dir-legend-out">EXIT (OUT)</span> counts <strong>+1 OUT</strong>.
          </span>
        )}
      </div>

      <div className="canvas-stage">
        <canvas
          ref={canvasRef}
          className="boundary-canvas"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={() => setCursorPt(null)}
        />
        {cursorPt && (
          <div className="cursor-hud">
            XY [{cursorPt.x}, {cursorPt.y}]
          </div>
        )}
      </div>

      <div className="controls-grid">
        {mode === "ZONE" ? (
          <div className="coord-group coord-group-zone">
            {([0, 1, 2, 3] as const).map((idx) => (
              <div key={idx} className="corner-pair">
                <label>
                  C{idx + 1} X
                  <input
                    type="number"
                    min={0}
                    max={video.width}
                    value={Math.round(zone.corners[idx].x)}
                    disabled={isProcessing}
                    onChange={(e) => updateZoneCoord(idx, "x", e.target.value)}
                  />
                </label>
                <label>
                  C{idx + 1} Y
                  <input
                    type="number"
                    min={0}
                    max={video.height}
                    value={Math.round(zone.corners[idx].y)}
                    disabled={isProcessing}
                    onChange={(e) => updateZoneCoord(idx, "y", e.target.value)}
                  />
                </label>
              </div>
            ))}
          </div>
        ) : (
          <div className="coord-group">
            <label>
              Point A &mdash; X1
              <input
                type="number"
                min={0}
                max={video.width}
                value={Math.round(boundary.p1.x)}
                disabled={isProcessing}
                onChange={(e) => updateLineCoord("p1", "x", e.target.value)}
              />
            </label>
            <label>
              Point A &mdash; Y1
              <input
                type="number"
                min={0}
                max={video.height}
                value={Math.round(boundary.p1.y)}
                disabled={isProcessing}
                onChange={(e) => updateLineCoord("p1", "y", e.target.value)}
              />
            </label>
            <label>
              Point B &mdash; X2
              <input
                type="number"
                min={0}
                max={video.width}
                value={Math.round(boundary.p2.x)}
                disabled={isProcessing}
                onChange={(e) => updateLineCoord("p2", "x", e.target.value)}
              />
            </label>
            <label>
              Point B &mdash; Y2
              <input
                type="number"
                min={0}
                max={video.height}
                value={Math.round(boundary.p2.y)}
                disabled={isProcessing}
                onChange={(e) => updateLineCoord("p2", "y", e.target.value)}
              />
            </label>
          </div>
        )}

        <div className="preset-actions-row">
          <div className="preset-buttons">
            <span className="preset-label">Presets:</span>
            {mode === "ZONE" ? (
              <>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={isProcessing}
                  onClick={() => applyZonePreset("center")}
                >
                  Center Box
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={isProcessing}
                  onClick={() => applyZonePreset("right-door")}
                >
                  Right Doorway
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={isProcessing}
                  onClick={() => applyZonePreset("full-corridor")}
                >
                  Wide Corridor
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={isProcessing}
                  onClick={() => applyLinePreset("horizontal")}
                >
                  Horizontal
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={isProcessing}
                  onClick={() => applyLinePreset("vertical")}
                >
                  Vertical
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={isProcessing}
                  onClick={() => applyLinePreset("diagonal")}
                >
                  Diagonal
                </button>
              </>
            )}
          </div>

          <div className="preset-buttons">
            {mode === "ZONE" && (
              <button
                type="button"
                className="btn btn-secondary"
                disabled={isProcessing}
                onClick={() => {
                  const { deg } = computeZoneInVector(zone);
                  const nextDeg = Math.round((deg + 90) % 360);
                  onChangeZone({ ...zone, direction_angle_deg: nextDeg });
                }}
                title="Rotate Entry (IN) / Exit (OUT) direction by 90 degrees"
              >
                <RotateCw size={15} />
                Rotate 90&deg;
              </button>
            )}
            <button
              type="button"
              className="btn btn-secondary"
              disabled={isProcessing}
              onClick={() => {
                if (mode === "ZONE") {
                  const { deg } = computeZoneInVector(zone);
                  const flippedDeg = Math.round((deg + 180) % 360);
                  onChangeZone({
                    ...zone,
                    direction_sign: zone.direction_sign === 1 ? -1 : 1,
                    direction_angle_deg: flippedDeg,
                  });
                } else {
                  onChangeBoundary({
                    ...boundary,
                    direction_sign: boundary.direction_sign === 1 ? -1 : 1,
                  });
                }
              }}
            >
              <ArrowLeftRight size={16} />
              Flip Entry (IN) Direction
            </button>
          </div>
        </div>

        <div className="run-row">
          {hasCachedTrajectories ? (
            <label className="cache-toggle">
              <input
                type="checkbox"
                checked={!forceFreshInference}
                disabled={isProcessing}
                onChange={(e) => setForceFreshInference(!e.target.checked)}
              />
              <Zap size={14} className="zap-icon" />
              <span>
                Instant boundary re-evaluation (reuse cached YOLO + ByteTrack trajectories)
              </span>
            </label>
          ) : (
            <span className="cache-hint">
              Runs pretrained YOLO11n person detection + ByteTrack +{" "}
              {mode === "ZONE" ? "4-corner zone engine" : "hysteresis tripwire FSM"}
            </span>
          )}

          <button
            type="button"
            className="btn btn-primary"
            disabled={isProcessing || !canRun}
            onClick={() => onRunCounting(hasCachedTrajectories && !forceFreshInference)}
          >
            <Play size={16} />
            {hasCachedTrajectories && !forceFreshInference
              ? "Re-Compute Crossings"
              : "Run Detection & Counting"}
          </button>
        </div>
      </div>
    </section>
  );
};
