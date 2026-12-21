import React, { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeftRight, Crosshair, Play, Zap } from "lucide-react";
import type {
  CountingBoundary,
  Point,
  VideoUploadResponse,
} from "../types/contracts";

interface LineConfiguratorProps {
  video: VideoUploadResponse;
  boundary: CountingBoundary;
  hasCachedTrajectories: boolean;
  isProcessing: boolean;
  onChangeBoundary: (next: CountingBoundary) => void;
  onRunCounting: (useCache: boolean) => void;
}

type DragMode = "p1" | "p2" | "new" | null;

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export const LineConfigurator: React.FC<LineConfiguratorProps> = ({
  video,
  boundary,
  hasCachedTrajectories,
  isProcessing,
  onChangeBoundary,
  onRunCounting,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const [imageLoaded, setImageLoaded] = useState(false);
  const [dragMode, setDragMode] = useState<DragMode>(null);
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
      const r = 10 * scale;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fillStyle = "#0f172a";
      ctx.fill();
      ctx.lineWidth = 2.5 * scale;
      ctx.strokeStyle = "#facc15";
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.font = `700 ${Math.round(11 * scale)}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, pt.x, pt.y);
    };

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

    // Spatial hysteresis confirmation band matching backend geometry.py
    const baseH = Math.max(10, 0.018 * Math.min(w, h));
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(boundary.p1.x + nx * baseH, boundary.p1.y + ny * baseH);
    ctx.lineTo(boundary.p2.x + nx * baseH, boundary.p2.y + ny * baseH);
    ctx.lineTo(boundary.p2.x - nx * baseH, boundary.p2.y - ny * baseH);
    ctx.lineTo(boundary.p1.x - nx * baseH, boundary.p1.y - ny * baseH);
    ctx.closePath();
    ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
    ctx.fill();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
    ctx.lineWidth = Math.max(1.5, w / 640);
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();

    // Main finite counting boundary segment A -> B
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(boundary.p1.x, boundary.p1.y);
    ctx.lineTo(boundary.p2.x, boundary.p2.y);
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 3.5 * scale;
    ctx.stroke();

    // Directional 'IN' normal arrow from midpoint
    const midX = 0.5 * (boundary.p1.x + boundary.p2.x);
    const midY = 0.5 * (boundary.p1.y + boundary.p2.y);
    const arrowLen = 46 * scale;
    const tipX = midX + nx * arrowLen;
    const tipY = midY + ny * arrowLen;

    ctx.beginPath();
    ctx.moveTo(midX, midY);
    ctx.lineTo(tipX, tipY);
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 3.5 * scale;
    ctx.stroke();

    // Arrowhead
    const headLen = 13 * scale;
    const angle = Math.atan2(ny, nx);
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(
      tipX - headLen * Math.cos(angle - Math.PI / 6),
      tipY - headLen * Math.sin(angle - Math.PI / 6),
    );
    ctx.lineTo(
      tipX - headLen * Math.cos(angle + Math.PI / 6),
      tipY - headLen * Math.sin(angle + Math.PI / 6),
    );
    ctx.closePath();
    ctx.fillStyle = "#22c55e";
    ctx.fill();

    // "ENTRY (IN)" badge near arrow tip
    const badgeText = "ENTRY (IN)";
    ctx.font = `700 ${Math.round(13 * scale)}px Inter, system-ui, sans-serif`;
    const metrics = ctx.measureText(badgeText);
    const bw = metrics.width + 14 * scale;
    const bh = 22 * scale;
    const bx = clamp(tipX + nx * 16 * scale - bw / 2, 6, w - bw - 6);
    const by = clamp(tipY + ny * 16 * scale - bh / 2, 6, h - bh - 6);
    ctx.fillStyle = "rgba(21, 128, 61, 0.92)";
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, 5);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(badgeText, bx + 7 * scale, by + 15.5 * scale);

    drawHandle(boundary.p1, "A");
    drawHandle(boundary.p2, "B");
    ctx.restore();
  }, [boundary, imageLoaded, video.height, video.width]);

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
    const hitRadius = Math.max(22, Math.min(video.width, video.height) * 0.04);

    if (Math.hypot(pt.x - boundary.p1.x, pt.y - boundary.p1.y) <= hitRadius) {
      setDragMode("p1");
    } else if (Math.hypot(pt.x - boundary.p2.x, pt.y - boundary.p2.y) <= hitRadius) {
      setDragMode("p2");
    } else {
      setDragMode("new");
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
    if (!dragMode || isProcessing) return;
    const pt = clientToVideoPoint(e.clientX, e.clientY);
    if (dragMode === "p1") {
      onChangeBoundary({ ...boundary, p1: pt });
    } else {
      onChangeBoundary({ ...boundary, p2: pt });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragMode) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      setDragMode(null);
    }
  };

  const updateNumericCoord = (
    endpoint: "p1" | "p2",
    axis: "x" | "y",
    raw: string,
  ) => {
    const parsed = Number(raw);
    if (Number.isNaN(parsed)) return;
    const limit = axis === "x" ? video.width : video.height;
    const clamped = clamp(Math.round(parsed), 0, limit);
    onChangeBoundary({
      ...boundary,
      [endpoint]: {
        ...boundary[endpoint],
        [axis]: clamped,
      },
    });
  };

  const applyPreset = (kind: "horizontal" | "vertical" | "diagonal") => {
    const w = video.width;
    const h = video.height;
    if (kind === "horizontal") {
      onChangeBoundary({
        ...boundary,
        p1: { x: Math.round(w * 0.12), y: Math.round(h * 0.55) },
        p2: { x: Math.round(w * 0.88), y: Math.round(h * 0.55) },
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

  const lineLength = Math.hypot(
    boundary.p2.x - boundary.p1.x,
    boundary.p2.y - boundary.p1.y,
  );

  return (
    <section className="card configurator-card">
      <div className="card-header-row">
        <div className="section-title">
          <Crosshair size={18} className="accent-icon" />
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

      <p className="helper-text">
        Drag handles <strong>A</strong> / <strong>B</strong> (or click-and-drag anywhere on
        the frame) to place the counting gate, or enter exact pixel coordinates below. The
        shaded band shows the hysteresis confirmation zone that filters boundary jitter and
        turn-backs.
      </p>

      <div className="canvas-stage">
        <canvas
          ref={canvasRef}
          className="boundary-canvas"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        />
      </div>

      <div className="controls-grid">
        <div className="coord-group">
          <label>
            Point A &mdash; X1
            <input
              type="number"
              min={0}
              max={video.width}
              value={Math.round(boundary.p1.x)}
              disabled={isProcessing}
              onChange={(e) => updateNumericCoord("p1", "x", e.target.value)}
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
              onChange={(e) => updateNumericCoord("p1", "y", e.target.value)}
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
              onChange={(e) => updateNumericCoord("p2", "x", e.target.value)}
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
              onChange={(e) => updateNumericCoord("p2", "y", e.target.value)}
            />
          </label>
        </div>

        <div className="preset-actions-row">
          <div className="preset-buttons">
            <span className="preset-label">Presets:</span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              disabled={isProcessing}
              onClick={() => applyPreset("horizontal")}
            >
              Horizontal
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              disabled={isProcessing}
              onClick={() => applyPreset("vertical")}
            >
              Vertical
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              disabled={isProcessing}
              onClick={() => applyPreset("diagonal")}
            >
              Diagonal
            </button>
          </div>

          <button
            type="button"
            className="btn btn-secondary"
            disabled={isProcessing}
            onClick={() =>
              onChangeBoundary({
                ...boundary,
                direction_sign: boundary.direction_sign === 1 ? -1 : 1,
              })
            }
          >
            <ArrowLeftRight size={16} />
            Flip Entry (IN) Direction
          </button>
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
              Runs pretrained YOLO11n person detection + ByteTrack + hysteresis crossing FSM
            </span>
          )}

          <button
            type="button"
            className="btn btn-primary"
            disabled={isProcessing || lineLength < 8}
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
