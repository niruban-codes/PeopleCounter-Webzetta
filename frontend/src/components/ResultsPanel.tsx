import React from "react";
import { Clock, Cpu, ListChecks } from "lucide-react";
import type { CountingResult, Telemetry } from "../types/contracts";

interface ResultsPanelProps {
  result: CountingResult;
  telemetry: Telemetry;
  onSeekToFrame: (frameIndex: number) => void;
}

export const ResultsPanel: React.FC<ResultsPanelProps> = ({
  result,
  telemetry,
  onSeekToFrame,
}) => {
  const hw = telemetry.hardware;

  return (
    <div className="results-two-col">
      <section className="card">
        <div className="card-header-row">
          <div className="section-title">
            <ListChecks size={18} className="accent-icon" />
            <h2>Crossing Event Log ({result.events.length})</h2>
          </div>
          <span className="helper-inline">Click any row to seek video</span>
        </div>

        {result.events.length === 0 ? (
          <div className="empty-events">
            No completed boundary crossings detected for the current line position.
          </div>
        ) : (
          <div className="events-table-wrap">
            <table className="events-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Direction</th>
                  <th>Track ID</th>
                  <th>Time</th>
                  <th>Frame</th>
                  <th>Gate (x, y)</th>
                </tr>
              </thead>
              <tbody>
                {result.events.map((ev) => (
                  <tr
                    key={ev.event_id}
                    className="clickable-row"
                    onClick={() => onSeekToFrame(ev.frame_index)}
                    title={`Jump video to frame ${ev.frame_index} (${ev.timestamp_sec.toFixed(2)}s)`}
                  >
                    <td>{ev.event_id}</td>
                    <td>
                      <span
                        className={`dir-badge ${ev.direction === "IN" ? "dir-in" : "dir-out"}`}
                      >
                        {ev.direction}
                      </span>
                    </td>
                    <td>ID #{ev.track_id}</td>
                    <td>
                      <Clock size={12} className="inline-icon" />{" "}
                      {ev.timestamp_sec.toFixed(2)}s
                    </td>
                    <td>{ev.frame_index}</td>
                    <td>
                      ({Math.round(ev.crossing_point.x)},{" "}
                      {Math.round(ev.crossing_point.y)})
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-header-row">
          <div className="section-title">
            <Cpu size={18} className="accent-icon" />
            <h2>Processing &amp; Hardware Telemetry</h2>
          </div>
          {telemetry.used_trajectory_cache && (
            <span className="pill pill-info">Trajectory Cache Hit</span>
          )}
        </div>

        <dl className="telemetry-list">
          <div>
            <dt>Total Processing Time</dt>
            <dd>
              <strong>{telemetry.total_processing_sec.toFixed(2)}s</strong> (
              {telemetry.effective_fps.toFixed(1)} FPS throughput)
            </dd>
          </div>
          <div>
            <dt>Stage Breakdown</dt>
            <dd>
              Detection/Tracking: {telemetry.inference_sec.toFixed(2)}s &bull;{" "}
              Counting/H.264 Encode: {telemetry.encoding_sec.toFixed(2)}s
            </dd>
          </div>
          <div>
            <dt>Person Detector</dt>
            <dd>{telemetry.detector_model}</dd>
          </div>
          <div>
            <dt>Object Tracker</dt>
            <dd>{telemetry.tracker_model}</dd>
          </div>
          <div>
            <dt>Hysteresis Band</dt>
            <dd>
              &plusmn;{result.hysteresis_px.toFixed(1)} px confirmation zone (
              {telemetry.frames_processed} frames)
            </dd>
          </div>
          <div>
            <dt>Hosting Environment</dt>
            <dd>{hw.hosting_platform}</dd>
          </div>
          <div>
            <dt>CPU &amp; Compute Quota</dt>
            <dd>
              {hw.cpu_model} ({hw.effective_vcpus} effective vCPU /{" "}
              {hw.onnx_threads_configured} ONNX threads)
            </dd>
          </div>
          <div>
            <dt>Memory Footprint</dt>
            <dd>
              Peak Process RSS: {telemetry.peak_rss_mb.toFixed(1)} MB /{" "}
              {hw.total_ram_mb} MB available
            </dd>
          </div>
        </dl>
      </section>
    </div>
  );
};
