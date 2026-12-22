import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Cpu,
  Loader2,
  Radar,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  fetchHealth,
  monitorJobUntilFinished,
  resetBackendSession,
  submitCountingJob,
  uploadVideoFile,
} from "./api/client";
import {
  AnnotatedPlayer,
  type AnnotatedPlayerHandle,
} from "./components/AnnotatedPlayer";
import { LineConfigurator } from "./components/LineConfigurator";
import { ResultsPanel } from "./components/ResultsPanel";
import { VideoUploader } from "./components/VideoUploader";
import type {
  AnchorMode,
  BoundaryMode,
  CountingBoundary,
  CountingZone,
  HealthResponse,
  JobStatusResponse,
  VideoUploadResponse,
} from "./types/contracts";

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [activeFileName, setActiveFileName] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [videoSession, setVideoSession] = useState<VideoUploadResponse | null>(
    null,
  );
  const [mode, setMode] = useState<BoundaryMode>("ZONE");
  const [anchorMode, setAnchorMode] = useState<AnchorMode>("CENTER");
  const [boundary, setBoundary] = useState<CountingBoundary | null>(null);
  const [zone, setZone] = useState<CountingZone | null>(null);
  const [activeJob, setActiveJob] = useState<JobStatusResponse | null>(null);
  const [hasCachedTrajectories, setHasCachedTrajectories] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [orbBoost, setOrbBoost] = useState(false);

  const stopMonitorRef = useRef<(() => void) | null>(null);
  const playerRef = useRef<AnnotatedPlayerHandle | null>(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => {
        // Health metadata is non-blocking; defaults apply until first API call
      });
    return () => {
      stopMonitorRef.current?.();
    };
  }, []);

  const isUploading = uploadProgress !== null;
  const isProcessing =
    activeJob?.status === "QUEUED" || activeJob?.status === "PROCESSING";
  const isBusy = isUploading || isProcessing;
  const isCompleted =
    activeJob?.status === "COMPLETED" &&
    Boolean(activeJob.annotated_video_url) &&
    Boolean(activeJob.result) &&
    Boolean(activeJob.telemetry);

  const pipelineStateLabel = isProcessing
    ? "SCANNING"
    : isUploading
      ? "INGESTING"
      : isCompleted
        ? "COMPLETE"
        : videoSession
          ? "ARMED"
          : "STANDBY";

  const scrollToSection = (id: string) => {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const handleCardPointerMove = (e: React.MouseEvent<HTMLElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    e.currentTarget.style.setProperty("--mx", `${e.clientX - rect.left}px`);
    e.currentTarget.style.setProperty("--my", `${e.clientY - rect.top}px`);
  };

  const handleSelectFile = async (file: File) => {
    stopMonitorRef.current?.();
    setErrorBanner(null);
    setActiveJob(null);
    setHasCachedTrajectories(false);
    setUploadProgress(0.02);

    const previousVideoId = videoSession?.video_id ?? null;
    try {
      const uploaded = await uploadVideoFile(
        file,
        previousVideoId,
        (fraction) => setUploadProgress(fraction),
      );
      setActiveFileName(file.name);
      setVideoSession(uploaded);
      setBoundary(uploaded.default_boundary);
      setZone(uploaded.default_zone);
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : "Failed to upload MP4 video.",
      );
    } finally {
      setUploadProgress(null);
    }
  };

  const handleResetAll = async () => {
    stopMonitorRef.current?.();
    const prevId = videoSession?.video_id ?? null;
    setActiveFileName(null);
    setVideoSession(null);
    setBoundary(null);
    setZone(null);
    setActiveJob(null);
    setHasCachedTrajectories(false);
    setErrorBanner(null);
    setUploadProgress(null);
    try {
      await resetBackendSession(prevId);
    } catch {
      // Best-effort server cleanup
    }
  };

  const handleRunCounting = async (useCache: boolean) => {
    if (!videoSession || !boundary || !zone) return;
    stopMonitorRef.current?.();
    setErrorBanner(null);

    try {
      const created = await submitCountingJob(
        videoSession.video_id,
        mode,
        anchorMode,
        boundary,
        zone,
        useCache,
      );
      setActiveJob(created);

      stopMonitorRef.current = monitorJobUntilFinished(
        created.job_id,
        (updated) => {
          setActiveJob(updated);
          if (updated.status === "COMPLETED") {
            setHasCachedTrajectories(true);
          } else if (updated.status === "FAILED") {
            setErrorBanner(
              updated.error_message || "Video processing job failed.",
            );
          }
        },
        (msg) => setErrorBanner(msg),
      );
    } catch (err) {
      setErrorBanner(
        err instanceof Error ? err.message : "Could not start counting job.",
      );
    }
  };

  const totalCrossings =
    activeJob?.result
      ? activeJob.result.total_in + activeJob.result.total_out
      : null;

  const measuredFps = activeJob?.telemetry?.effective_fps ?? null;

  return (
    <div className="cyber-viewport">
      {/* Architectural Neon Structural Rails & Corner Pinwheel Nodes */}
      <div className="cyber-rail cyber-rail-left" aria-hidden="true" />
      <div className="cyber-rail cyber-rail-right" aria-hidden="true" />

      <div className="app-shell">
        {/* Top Navigation Bar */}
        <header className="cyber-nav">
          <div className="cyber-brand">
            <span className="brand-wordmark">NEURO.CV</span>
            <span className="brand-tag">WEBZETTA</span>
          </div>

          <nav className="cyber-nav-links" aria-label="Workspace sections">
            <button
              type="button"
              className="nav-link nav-link-active"
              onClick={() => scrollToSection("section-source")}
            >
              Source
            </button>
            <button
              type="button"
              className={`nav-link ${videoSession ? "nav-link-ready" : ""}`}
              onClick={() => scrollToSection("section-boundary")}
              disabled={!videoSession}
            >
              Boundary
            </button>
            <button
              type="button"
              className={`nav-link ${isCompleted ? "nav-link-ready" : ""}`}
              onClick={() => scrollToSection("section-playback")}
              disabled={!isCompleted}
            >
              Playback
            </button>
            <button
              type="button"
              className={`nav-link ${isCompleted ? "nav-link-ready" : ""}`}
              onClick={() => scrollToSection("section-events")}
              disabled={!isCompleted}
            >
              Telemetry
            </button>
          </nav>

          <div className="cyber-nav-actions">
            {health && (
              <div className="env-chip" title={health.hardware.cpu_model}>
                <span className="status-dot" />
                <ShieldCheck size={13} />
                <span>{health.hardware.hosting_platform}</span>
              </div>
            )}
            <button
              type="button"
              className="btn btn-cyber-cta btn-sm"
              onClick={() =>
                videoSession
                  ? scrollToSection("section-boundary")
                  : scrollToSection("section-source")
              }
            >
              {videoSession ? "Configure Zone" : "Launch Counter"}
            </button>
          </div>
        </header>

        {/* Horizontal Divider Rail + Top Corner Orbital Nodes */}
        <div className="cyber-divider-row" aria-hidden="true">
          <span className="corner-node corner-node-left" />
          <span className="corner-node corner-node-right" />
        </div>

        {/* Cyber Future Hero Section */}
        <section className="cyber-hero">
          <div className="hero-title-wrap">
            <span className="hero-eyebrow">
              YOLO11N-ONNX // BYTETRACK MULTI-OBJECT // BIDIRECTIONAL FSM
            </span>
            <h1 className="hero-title" data-text="Cyber Vision">
              Cyber Vision
            </h1>
          </div>

          <div className="hero-mid-grid">
            {/* Left Callout + Signature Neon Elbow Trace & Pulsing Beacon Orb */}
            <div className="hero-callout-left">
              <div className="callout-header">
                <span className="callout-bullet" />
                <span className="callout-title">Neural Flow &amp; Zones</span>
                <div className="elbow-trace" aria-hidden="true">
                  <span className="elbow-h" />
                  <span className="elbow-v" />
                </div>
              </div>
              <p className="callout-desc">
                Real-time person detection, occlusion-resilient tracking, and
                360&deg; bidirectional doorway counting on pure CPU cloud
                compute.
              </p>

              <button
                type="button"
                className={`beacon-orb-btn ${isProcessing ? "beacon-scanning" : ""} ${orbBoost ? "beacon-boost" : ""}`}
                onClick={() => {
                  setOrbBoost(true);
                  window.setTimeout(() => setOrbBoost(false), 650);
                  scrollToSection(
                    isCompleted
                      ? "section-playback"
                      : videoSession
                        ? "section-boundary"
                        : "section-source",
                  );
                }}
                title={`Pipeline State: ${pipelineStateLabel} — Click to jump to active stage`}
              >
                <span className="orb-ring orb-ring-outer" />
                <span className="orb-ring orb-ring-mid" />
                <span className="orb-core" />
                <span className="orb-caption">{pipelineStateLabel}</span>
              </button>
            </div>

            {/* Right Callout (News & Updates Style) */}
            <div className="hero-callout-right">
              <div className="callout-kicker">REAL-TIME</div>
              <div className="callout-strong">TELEMETRY</div>
              <p className="callout-desc">
                Draw a 4-corner doorway polygon or tripwire, aim the 360&deg;
                entry vector, and inspect frame-synchronized IN / OUT events.
              </p>
              <button
                type="button"
                className="btn btn-cyber-cta btn-sm"
                onClick={() =>
                  scrollToSection(
                    isCompleted ? "section-playback" : "section-source",
                  )
                }
              >
                <Sparkles size={14} />
                {isCompleted ? "Inspect Results" : "Start Analysis"}
              </button>
            </div>
          </div>

          {/* Bottom 3-Column Cyber Bento Strip (Matching Screenshot's 82,780K+ & 20+ Cards) */}
          <div className="hero-bento-grid">
            <div
              className="bento-card bento-card-wide"
              onMouseMove={handleCardPointerMove}
            >
              <div className="bento-avatar-frame" aria-hidden="true">
                <Radar size={34} className="bento-radar-icon" />
                <span className="bento-avatar-scan" />
              </div>
              <div className="bento-metric-body">
                <div className="bento-big-number">
                  {totalCrossings !== null
                    ? `${activeJob!.result!.total_in} IN / ${activeJob!.result!.total_out} OUT`
                    : "YOLO11N"}
                </div>
                <div className="bento-subtitle">
                  {totalCrossings !== null
                    ? `${totalCrossings} Verified Boundary Crossings`
                    : "Experience Neural Counting"}
                </div>
                <p className="bento-caption">
                  {activeFileName
                    ? `Active clip: ${activeFileName}`
                    : "Static-fixture suppression + doorway portal emergence engine."}
                </p>
              </div>
            </div>

            <div className="bento-copy-col">
              <div className="callout-kicker">VISION AND</div>
              <div className="callout-strong">PRECISION</div>
              <p className="callout-desc">
                Fused single-pass ONNX + PyAV H.264 pipeline with RFC 7233 range
                streaming and sub-frame event seeking.
              </p>
            </div>

            <div
              className="bento-card bento-card-stat"
              onMouseMove={handleCardPointerMove}
            >
              <div className="bento-big-number">
                {measuredFps !== null ? `${measuredFps.toFixed(1)}` : "24+"}
              </div>
              <div className="bento-subtitle">
                {measuredFps !== null ? "Measured FPS" : "FPS Pipeline"}
              </div>
              <span className="bento-micro-tag">
                <Cpu size={12} /> {health?.model_path ?? "yolo11n.onnx"}
              </span>
            </div>
          </div>
        </section>

        {/* Main Interactive Application Workspace */}
        <main className="main-content">
          {errorBanner && (
            <div className="error-alert" role="alert">
              <AlertCircle size={18} />
              <span>{errorBanner}</span>
            </div>
          )}

          <div id="section-source" onMouseMove={handleCardPointerMove}>
            <VideoUploader
              maxUploadMb={health?.max_upload_mb ?? 50}
              maxDurationSec={health?.max_duration_sec ?? 90}
              isBusy={isBusy}
              uploadProgress={uploadProgress}
              hasActiveSession={videoSession !== null}
              activeFileName={activeFileName}
              onSelectFile={(f) => void handleSelectFile(f)}
              onResetAll={() => void handleResetAll()}
              onClientValidationError={(msg) => setErrorBanner(msg)}
            />
          </div>

          {videoSession && boundary && zone && (
            <div id="section-boundary" onMouseMove={handleCardPointerMove}>
              <LineConfigurator
                key={videoSession.video_id}
                video={videoSession}
                mode={mode}
                anchorMode={anchorMode}
                boundary={boundary}
                zone={zone}
                hasCachedTrajectories={hasCachedTrajectories}
                isProcessing={isProcessing}
                onChangeMode={setMode}
                onChangeAnchorMode={setAnchorMode}
                onChangeBoundary={setBoundary}
                onChangeZone={setZone}
                onRunCounting={(useCache) => void handleRunCounting(useCache)}
              />
            </div>
          )}

          {isProcessing && activeJob && (
            <section className="card processing-card">
              <div className="processing-row">
                <Loader2 size={20} className="spin-icon" />
                <div className="processing-copy">
                  <strong>{activeJob.stage_message}</strong>
                  <span>
                    Running neural person detection, ByteTrack association, and
                    bidirectional counting...
                  </span>
                </div>
                <span className="processing-pct">
                  {Math.round(activeJob.progress * 100)}%
                </span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.max(4, Math.round(activeJob.progress * 100))}%`,
                  }}
                />
              </div>
            </section>
          )}

          {isCompleted &&
            activeJob?.annotated_video_url &&
            activeJob.result &&
            activeJob.telemetry && (
              <>
                <div id="section-playback">
                  <AnnotatedPlayer
                    ref={playerRef}
                    videoUrl={activeJob.annotated_video_url}
                    result={activeJob.result}
                  />
                </div>
                <div id="section-events">
                  <ResultsPanel
                    result={activeJob.result}
                    telemetry={activeJob.telemetry}
                    onSeekToFrame={(f) => playerRef.current?.seekToFrame(f)}
                  />
                </div>
              </>
            )}
        </main>

        {/* Bottom Architectural Divider Rail + Bottom Corner Orbital Nodes */}
        <footer className="cyber-footer">
          <div className="cyber-divider-row cyber-divider-bottom" aria-hidden="true">
            <span className="corner-node corner-node-left" />
            <span className="corner-node corner-node-right" />
          </div>
          <div className="footer-copy">
            <span>NEURO.CV // WEBZETTA AI PEOPLE COUNTER</span>
            <span>ONNX RUNTIME CPU &bull; BYTETRACK &bull; PYAV H.264</span>
          </div>
        </footer>
      </div>
    </div>
  );
};
