"""
CLI Benchmark Evaluator for Reference & Unseen MP4 Clips.
Runs the full production pipeline (PyAV Normalizer -> ONNXYOLODetector -> ByteTrack -> CountingEngine)
and outputs a Markdown test table + detailed JSON report.

Usage:
    python scripts/evaluate_clips.py --video ../data/reference_videos/clip1.mp4 --line 200,360,1000,360 --dir 1
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings  # noqa: E402
from app.core.telemetry import probe_hardware_environment  # noqa: E402
from app.cv.detector import ONNXYOLODetector  # noqa: E402
from app.domain.models import CountingBoundary, Point  # noqa: E402
from app.services.pipeline import VideoProcessingPipeline  # noqa: E402
from app.video.io import probe_and_extract_preview  # noqa: E402


def parse_line(raw: str, width: int, height: int) -> tuple[Point, Point]:
    if raw.strip().lower() == "auto-horizontal":
        return Point(width * 0.12, height * 0.55), Point(width * 0.88, height * 0.55)
    if raw.strip().lower() == "auto-vertical":
        return Point(width * 0.50, height * 0.12), Point(width * 0.50, height * 0.88)
    parts = [float(v.strip()) for v in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--line must be 'x1,y1,x2,y2', 'auto-horizontal', or 'auto-vertical'")
    return Point(parts[0], parts[1]), Point(parts[2], parts[3])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate People Counter on an MP4 video.")
    parser.add_argument("--video", type=Path, required=True, help="Path to input MP4 file")
    parser.add_argument(
        "--line",
        type=str,
        default="auto-horizontal",
        help="Counting line 'x1,y1,x2,y2' or 'auto-horizontal' / 'auto-vertical'",
    )
    parser.add_argument(
        "--dir",
        type=int,
        choices=[1, -1],
        default=1,
        help="Entry ('IN') normal sign (+1 or -1)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save annotated output MP4",
    )
    args = parser.parse_args()

    settings = get_settings()
    hw = probe_hardware_environment(settings.onnx_intra_op_threads)
    detector = ONNXYOLODetector(
        model_path=settings.resolved_model_path,
        conf_threshold=settings.detection_conf_threshold,
        iou_threshold=settings.detection_iou_threshold,
        input_size=settings.detection_input_size,
        intra_op_threads=settings.onnx_intra_op_threads,
    )
    pipeline = VideoProcessingPipeline(
        detector=detector,
        hardware_env=hw,
        max_frames=settings.max_frames,
        detection_frame_stride=settings.detection_frame_stride,
        tracker_activation_threshold=settings.tracker_activation_threshold,
        tracker_lost_buffer_seconds=settings.tracker_lost_buffer_seconds,
        tracker_min_matching_threshold=settings.tracker_min_matching_threshold,
        tracker_min_consecutive_frames=settings.tracker_min_consecutive_frames,
    )

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        preview_path = tmp_dir / "preview.jpg"
        meta = probe_and_extract_preview(
            video_path=args.video,
            preview_jpeg_path=preview_path,
            max_duration_sec=settings.max_duration_sec,
            max_frames=settings.max_frames,
            max_long_side=settings.max_video_long_side,
        )
        p1, p2 = parse_line(args.line, meta.width, meta.height)
        boundary = CountingBoundary(p1=p1, p2=p2, direction_sign=args.dir)
        out_mp4 = args.output if args.output else (tmp_dir / "annotated.mp4")

        t0 = time.perf_counter()
        res, _ = pipeline.run_single_pass_fused(
            video_path=args.video,
            output_video_path=out_mp4,
            metadata=meta,
            boundary=boundary,
            overall_start_perf=t0,
        )

    payload = {
        "video": args.video.name,
        "resolution": f"{meta.width}x{meta.height}",
        "fps": meta.fps,
        "duration_sec": meta.duration_sec,
        "boundary": {
            "p1": [round(p1.x, 1), round(p1.y, 1)],
            "p2": [round(p2.x, 1), round(p2.y, 1)],
            "direction_sign": args.dir,
        },
        "total_in": res.summary.total_in,
        "total_out": res.summary.total_out,
        "events": [
            {
                "id": e.event_id,
                "track_id": e.track_id,
                "direction": e.direction.value,
                "frame": e.frame_index,
                "time_sec": e.timestamp_sec,
            }
            for e in res.summary.events
        ],
        "processing_sec": res.telemetry.total_processing_sec,
        "effective_fps": res.telemetry.effective_fps,
        "peak_rss_mb": res.telemetry.peak_rss_mb,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
