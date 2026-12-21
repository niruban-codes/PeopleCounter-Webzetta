import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import { Activity, Film } from "lucide-react";
import type { CountingResult } from "../types/contracts";

export interface AnnotatedPlayerHandle {
  seekToFrame: (frameIndex: number) => void;
}

interface AnnotatedPlayerProps {
  videoUrl: string;
  result: CountingResult;
}

type VideoWithRVFC = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    callback: (now: DOMHighResTimeStamp, metadata: { mediaTime: number }) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

export const AnnotatedPlayer = forwardRef<
  AnnotatedPlayerHandle,
  AnnotatedPlayerProps
>(({ videoUrl, result }, ref) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);

  const syncFromVideo = useCallback(() => {
    const vid = videoRef.current;
    if (!vid) return;
    const t = vid.currentTime || 0;
    const maxFrame = Math.max(0, result.total_frames - 1);
    // Integer-frame CFR sync clamped to [0, total_frames - 1] prevents float drift and end-of-clip overflow
    const frameIdx = Math.min(
      maxFrame,
      Math.max(0, Math.floor(t * result.fps + 1e-3)),
    );
    setCurrentTimeSec(t);
    setCurrentFrame(frameIdx);
  }, [result.fps, result.total_frames]);

  useImperativeHandle(
    ref,
    () => ({
      seekToFrame: (frameIndex: number) => {
        const vid = videoRef.current;
        if (!vid) return;
        // Offset +0.05 frames inside target frame interval to avoid IEEE-754 downward float rounding
        vid.currentTime = Math.max(0, (frameIndex + 0.05) / result.fps);
        syncFromVideo();
      },
    }),
    [result.fps, syncFromVideo],
  );

  useEffect(() => {
    const vid = videoRef.current as VideoWithRVFC | null;
    if (!vid) return;

    setCurrentFrame(0);
    setCurrentTimeSec(0);

    let rvfcId: number | null = null;
    const scheduleRVFC = () => {
      if (typeof vid.requestVideoFrameCallback === "function") {
        rvfcId = vid.requestVideoFrameCallback(() => {
          syncFromVideo();
          scheduleRVFC();
        });
      }
    };
    scheduleRVFC();

    const events = [
      "timeupdate",
      "seeking",
      "seeked",
      "play",
      "pause",
      "loadedmetadata",
      "ended",
    ] as const;
    for (const ev of events) {
      vid.addEventListener(ev, syncFromVideo);
    }

    return () => {
      if (
        rvfcId !== null &&
        typeof vid.cancelVideoFrameCallback === "function"
      ) {
        vid.cancelVideoFrameCallback(rvfcId);
      }
      for (const ev of events) {
        vid.removeEventListener(ev, syncFromVideo);
      }
    };
  }, [syncFromVideo, videoUrl]);

  const { timelineIn, timelineOut } = useMemo(() => {
    let inCount = 0;
    let outCount = 0;
    for (const ev of result.events) {
      if (ev.frame_index <= currentFrame) {
        if (ev.direction === "IN") inCount += 1;
        else outCount += 1;
      }
    }
    return { timelineIn: inCount, timelineOut: outCount };
  }, [currentFrame, result.events]);

  return (
    <section className="card player-card">
      <div className="card-header-row">
        <div className="section-title">
          <Film size={18} className="accent-icon" />
          <h2>3. Annotated Video &amp; Timeline-Synchronized Counts</h2>
        </div>
        <span className="pill">
          Frame {currentFrame} / {Math.max(0, result.total_frames - 1)} &bull;{" "}
          {currentTimeSec.toFixed(2)}s
        </span>
      </div>

      <div className="kpi-banner-grid">
        <div className="kpi-group">
          <div className="kpi-group-title">
            <Activity size={14} />
            Live Timeline Count (at {currentTimeSec.toFixed(2)}s)
          </div>
          <div className="kpi-pair">
            <div className="kpi-box kpi-in">
              <span className="kpi-label">TIMELINE IN</span>
              <span className="kpi-value">{timelineIn}</span>
            </div>
            <div className="kpi-box kpi-out">
              <span className="kpi-label">TIMELINE OUT</span>
              <span className="kpi-value">{timelineOut}</span>
            </div>
          </div>
        </div>

        <div className="kpi-group">
          <div className="kpi-group-title">Completed Clip Final Totals</div>
          <div className="kpi-pair">
            <div className="kpi-box kpi-in-solid">
              <span className="kpi-label">FINAL TOTAL IN</span>
              <span className="kpi-value">{result.total_in}</span>
            </div>
            <div className="kpi-box kpi-out-solid">
              <span className="kpi-label">FINAL TOTAL OUT</span>
              <span className="kpi-value">{result.total_out}</span>
            </div>
          </div>
        </div>
      </div>

      <div className="video-wrapper">
        <video
          key={videoUrl}
          ref={videoRef}
          src={videoUrl}
          controls
          playsInline
          preload="metadata"
          className="annotated-video"
        />
      </div>
    </section>
  );
});

AnnotatedPlayer.displayName = "AnnotatedPlayer";
