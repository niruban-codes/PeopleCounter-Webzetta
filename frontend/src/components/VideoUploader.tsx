import React, { useRef, useState } from "react";
import { RotateCcw, Upload, Video } from "lucide-react";

interface VideoUploaderProps {
  maxUploadMb: number;
  maxDurationSec: number;
  isBusy: boolean;
  uploadProgress: number | null;
  hasActiveSession: boolean;
  activeFileName: string | null;
  onSelectFile: (file: File) => void;
  onResetAll: () => void;
  onClientValidationError: (msg: string) => void;
}

export const VideoUploader: React.FC<VideoUploaderProps> = ({
  maxUploadMb,
  maxDurationSec,
  isBusy,
  uploadProgress,
  hasActiveSession,
  activeFileName,
  onSelectFile,
  onResetAll,
  onClientValidationError,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const validateAndDispatch = (file: File | undefined) => {
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".mp4") && file.type !== "video/mp4") {
      onClientValidationError(
        "Invalid file format. Please select an MP4 (.mp4) video clip.",
      );
      return;
    }
    if (file.size === 0) {
      onClientValidationError("Selected file is empty (0 bytes).");
      return;
    }
    const sizeMb = file.size / (1024 * 1024);
    if (sizeMb > maxUploadMb) {
      onClientValidationError(
        `File size (${sizeMb.toFixed(1)} MB) exceeds the ${maxUploadMb} MB upload limit.`,
      );
      return;
    }
    onSelectFile(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    if (isBusy) return;
    const file = e.dataTransfer.files?.[0];
    validateAndDispatch(file);
  };

  return (
    <section className="card uploader-card">
      <div className="card-header-row">
        <div className="section-title">
          <Video size={18} className="accent-icon" />
          <h2>1. Video Source</h2>
        </div>
        {hasActiveSession && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={isBusy}
            onClick={onResetAll}
            title="Clear current video, reset IN/OUT counters, and purge tracking state"
          >
            <RotateCcw size={15} />
            Fresh Upload / Reset State
          </button>
        )}
      </div>

      <div
        className={`dropzone ${dragActive ? "dropzone-active" : ""} ${isBusy ? "dropzone-disabled" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!isBusy) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
        onClick={() => {
          if (!isBusy) inputRef.current?.click();
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,.mp4"
          className="sr-only"
          disabled={isBusy}
          onChange={(e) => {
            const f = e.target.files?.[0];
            validateAndDispatch(f);
            e.target.value = "";
          }}
        />
        <Upload size={26} className="dropzone-icon" />
        <div className="dropzone-copy">
          {activeFileName ? (
            <>
              <strong>Loaded: {activeFileName}</strong>
              <span>Click or drop a new MP4 clip to replace &amp; reset all counters</span>
            </>
          ) : (
            <>
              <strong>Drop an MP4 video clip here, or click to browse</strong>
              <span>
                Supports 720p+ MP4 clips (15s reference clips &amp; up to {maxDurationSec}s /{" "}
                {maxUploadMb} MB)
              </span>
            </>
          )}
        </div>
      </div>

      {uploadProgress !== null && (
        <div className="progress-block">
          <div className="progress-label-row">
            <span>Uploading &amp; probing MP4 container...</span>
            <span>{Math.round(uploadProgress * 100)}%</span>
          </div>
          <div className="progress-track">
            <div
              className="progress-fill"
              style={{ width: `${Math.max(4, Math.round(uploadProgress * 100))}%` }}
            />
          </div>
        </div>
      )}
    </section>
  );
};
