import React, { useState } from "react";
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Code2,
  Layers,
  ShieldAlert,
} from "lucide-react";

type DisclosureTab = "stack" | "custom" | "ai";

export const DisclosurePanel: React.FC = () => {
  const [expanded, setExpanded] = useState(false);
  const [activeTab, setActiveTab] = useState<DisclosureTab>("custom");

  return (
    <section className="card disclosure-card" aria-label="Technical and AI Disclosure">
      <button
        type="button"
        className="disclosure-toggle"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
      >
        <div className="section-title">
          <ShieldAlert size={18} className="accent-icon" />
          <h2>Technical Stack, Custom Logic &amp; AI Disclosure</h2>
        </div>
        <div className="disclosure-toggle-meta">
          <span className="pill">
            {expanded ? "Hide Details" : "Inspect Implementation & Disclosure"}
          </span>
          {expanded ? (
            <ChevronUp size={18} className="accent-icon" />
          ) : (
            <ChevronDown size={18} className="accent-icon" />
          )}
        </div>
      </button>

      {expanded && (
        <div className="disclosure-body">
          <div className="disclosure-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "custom"}
              className={`disclosure-tab ${activeTab === "custom" ? "disclosure-tab-active" : ""}`}
              onClick={() => setActiveTab("custom")}
            >
              <Code2 size={14} />
              What Was Implemented &amp; Modified
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "stack"}
              className={`disclosure-tab ${activeTab === "stack" ? "disclosure-tab-active" : ""}`}
              onClick={() => setActiveTab("stack")}
            >
              <Layers size={14} />
              External Libraries &amp; Pretrained Models
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "ai"}
              className={`disclosure-tab ${activeTab === "ai" ? "disclosure-tab-active" : ""}`}
              onClick={() => setActiveTab("ai")}
            >
              <Bot size={14} />
              AI Tools Disclosure
            </button>
          </div>

          {activeTab === "custom" && (
            <div className="disclosure-grid" role="tabpanel">
              <div className="disclosure-item">
                <h3>4-Corner Doorway Zone &amp; 360&deg; Vector FSM</h3>
                <p>
                  Custom ray-casting polygon engine supporting pass-through
                  counting, turn-back rejection, doorway portal vanish/emergence
                  confirmation, 360&deg; draggable entry direction aiming, and
                  Body Center (50%) / Feet (85%) anchor selection.
                </p>
              </div>
              <div className="disclosure-item">
                <h3>Hysteresis Tripwire Line FSM</h3>
                <p>
                  Custom finite-segment line crossing state machine with
                  adaptive spatial hysteresis bands, leg-occlusion vertical
                  height stabilization, and cooldown debouncing to prevent
                  boundary jitter double-counts.
                </p>
              </div>
              <div className="disclosure-item">
                <h3>Static-Fixture Suppression &amp; Origin Preservation</h3>
                <p>
                  Motion-gated tracker wrapper around ByteTrack that filters
                  stationary street signs/poles while preserving each
                  track&apos;s initial spawn bounding box so delayed doorway
                  exits are still counted accurately.
                </p>
              </div>
              <div className="disclosure-item">
                <h3>CPU Inference &amp; H.264 Encoding Pipeline</h3>
                <p>
                  Single-pass fused pipeline combining ONNX Runtime CPU
                  inference, adaptive frame striding with linear box
                  interpolation, background PyAV H.264 encoding, and RFC 7233
                  range-streamed playback synced to frame events.
                </p>
              </div>
            </div>
          )}

          {activeTab === "stack" && (
            <div className="disclosure-grid" role="tabpanel">
              <div className="disclosure-item">
                <h3>Detection &amp; Tracking</h3>
                <p>
                  Pretrained <strong>YOLO11n</strong> (Ultralytics, exported to
                  ONNX opset 18 for CPU inference via{" "}
                  <strong>ONNX Runtime</strong>, COCO class 0 person-only) +{" "}
                  <strong>supervision</strong> ByteTrack implementation.
                </p>
              </div>
              <div className="disclosure-item">
                <h3>Video I/O &amp; Annotation</h3>
                <p>
                  <strong>PyAV</strong> (FFmpeg H.264 / yuv420p CFR decode &amp;
                  encode, portrait <code>tkhd</code> rotation handling) +{" "}
                  <strong>OpenCV</strong> (letterbox preprocessing, NMS, and
                  ROI-blended frame annotations).
                </p>
              </div>
              <div className="disclosure-item">
                <h3>Backend &amp; Security</h3>
                <p>
                  <strong>FastAPI</strong> + <strong>Uvicorn</strong> +{" "}
                  <strong>Pydantic v2</strong> with streamed MP4 magic-byte
                  validation, UUIDv4 isolated storage, per-IP rate limiting, and
                  30-minute TTL session cleanup.
                </p>
              </div>
              <div className="disclosure-item">
                <h3>Frontend &amp; Deployment</h3>
                <p>
                  <strong>React 19</strong> + <strong>TypeScript</strong> +{" "}
                  <strong>Vite</strong> + HTML5 Canvas interactive boundary
                  editor, packaged in a single container and hosted on Azure
                  Container Apps (CPU).
                </p>
              </div>
            </div>
          )}

          {activeTab === "ai" && (
            <div className="disclosure-single" role="tabpanel">
              <p>
                An AI coding assistant (Google Antigravity) was used during
                development to accelerate scaffolding, UI styling, unit test
                authoring, and debugging of edge cases (such as static-sign
                suppression, doorway perspective/emergence tracking, and CPU
                threading optimization).
              </p>
              <p>
                All counting rules, state-machine transitions, coordinate
                transforms, real-footage test evaluations, and deployment
                configurations were reviewed, locally tested against real
                reference clips, and verified end-to-end. No hardcoded counts or
                prerecorded results are used; every uploaded MP4 runs live
                neural inference on the server.
              </p>
            </div>
          )}
        </div>
      )}
    </section>
  );
};
