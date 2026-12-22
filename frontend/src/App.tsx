import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, Loader2, ShieldCheck } from "lucide-react";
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

  return (
    <div className="app-shell">
      <header className="top-header">
        <div>
          <span className="eyebrow">CV.ANALYTICS // BIDIRECTIONAL TELEMETRY ENGINE</span>
          <h1>People Detection, Tracking &amp; Bidirectional Counting</h1>
          <p className="subtitle">
            YOLO11N-ONNX [CPU] &bull; BYTETRACK MULTI-OBJECT &bull; HYSTERESIS TRIPWIRE FSM
          </p>
        </div>
        {health && (
          <div className="env-chip" title={health.hardware.cpu_model}>
            <span className="status-dot" />
            <ShieldCheck size={14} />
            <span>
              ONLINE // {health.hardware.hosting_platform} &bull; {health.model_path}
            </span>
          </div>
        )}
      </header>

      <main className="main-content">
        {errorBanner && (
          <div className="error-alert" role="alert">
            <AlertCircle size={18} />
            <span>{errorBanner}</span>
          </div>
        )}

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

        {videoSession && boundary && zone && (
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
        )}

        {isProcessing && activeJob && (
          <section className="card processing-card">
            <div className="processing-row">
              <Loader2 size={20} className="spin-icon" />
              <div className="processing-copy">
                <strong>{activeJob.stage_message}</strong>
                <span>
                  Running real neural network inference and bidirectional state
                  tracking...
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

        {activeJob?.status === "COMPLETED" &&
          activeJob.annotated_video_url &&
          activeJob.result &&
          activeJob.telemetry && (
            <>
              <AnnotatedPlayer
                ref={playerRef}
                videoUrl={activeJob.annotated_video_url}
                result={activeJob.result}
              />
              <ResultsPanel
                result={activeJob.result}
                telemetry={activeJob.telemetry}
                onSeekToFrame={(f) => playerRef.current?.seekToFrame(f)}
              />
            </>
          )}
      </main>
    </div>
  );
};
