# System Architecture

## 1. Overview
This application implements **People Detection, Tracking, and Bidirectional Line/Zone Counting** as a **Single-Container Modular Monolith**:
- **Frontend**: React 19 + TypeScript + Vite single-page application providing MP4 upload, server-assisted first-frame boundary configuration (both interactive drag-and-drop canvas and explicit `(x1, y1, x2, y2)` coordinate inputs + `IN`/`OUT` normal flip), Constant-Frame-Rate (CFR) video playback with integer-frame synchronized `IN`/`OUT` counters, clickable crossing event timeline, and runtime hardware telemetry.
- **Backend**: FastAPI (Python 3.12) enforcing strict security guards (streamed byte limit, ISO `ftyp` magic-byte check, UUIDv4 directory isolation, IP rate limiting, CSP headers, 30-minute ephemeral TTL cleanup) and serving RFC 7233 `206 Partial Content` Range video streams via Starlette `FileResponse`.
- **Computer Vision & Domain Pipeline**:
  1. **Canonical Video I/O (`app/video/io.py`)**: PyAV (`av`) reader that honors MP4 `displaymatrix`/`rotate` metadata (`90°/180°/270°` mobile portrait clips), scales `> 1280px` inputs down proportionally, aligns dimensions to even integers for `yuv420p`, extracts an upright preview JPEG, and encodes output frames at strict CFR using `libx264` (`preset=ultrafast`, `pix_fmt=yuv420p`).
  2. **Person Detection (`app/cv/detector.py`)**: Pretrained `YOLO11n` exported to ONNX (`yolo11n.onnx`) running on `onnxruntime` (CPU) with cgroup-aware thread bounds, bounded memory arena, and pre-NMS COCO class `0` (`person`) filtering.
  3. **Multi-Object Tracking (`app/cv/tracker.py`)**: MIT-licensed `supervision.ByteTrack` wrapped behind `MultiObjectTracker` Protocol with FPS-adaptive persistence (`lost_track_buffer = max(8, round(1.2 * fps))`).
  4. **Pure Domain Counting Engine (`app/domain/`)**: Zero external CV/web imports. Evaluates piecewise consecutive trajectory steps `P_{t-1} -> P_t` against finite gate `A -> B` paired with an adaptive spatial hysteresis confirmation band `[-H, +H]` and per-track Finite State Machine (`ArmedNeg`, `ArmedPos`, `PendingIn`, `PendingOut`, `UnarmedBuffer`).

## 2. Two-Stage Execution & Ephemeral Trajectory Cache
To eliminate redundant neural network inference when an evaluator refines the counting boundary or flips `IN`/`OUT` direction on an uploaded clip:
- **Stage A (Detect + Track)**: Streams decoded frames in `O(1)` frame memory through `ONNXYOLODetector` and `SupervisionByteTracker`, caching compact per-frame `TrackedObject` coordinates (~40 KB per 15s video) keyed by `video_id`.
- **Stage B (Count + Annotate)**: Runs `CountingEngine` across the cached trajectories and re-encodes the annotated H.264 MP4 (timing not benchmarked separately).
- Uploading a fresh video or clicking **Reset** purges active jobs and resets all tracking/counting state (`REQ-05`).
