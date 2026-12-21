# Technical Decision Records (ADRs)

## ADR-01: Modular Monolith Over Distributed Microservices
- **Context**: Assessment scope covers short MP4 uploads (15s+ @ 720p, <= 25–50 MB) deployed to a free cloud tier without authentication, databases, or RTSP streams.
- **Decision**: Single-container Modular Monolith (FastAPI serving compiled React SPA + `/api/v1/*`, in-memory bounded worker + TTL file cleanup).
- **Rationale**: Eliminates Redis/Celery/Postgres operational overhead and memory footprint while keeping domain boundaries strictly separated in Python packages.

## ADR-02: ONNX Runtime (`YOLO11n`) Over Full PyTorch in Production
- **Context**: Shipping PyTorch (`torch` + `ultralytics`) inside Docker requires ~2.5 GB image storage and ~1.0–1.2 GB runtime RSS, causing immediate OOM kills on 512 MB free containers (Render/Koyeb) and OpenMP thread contention on fractional cloud vCPUs.
- **Decision**: Export pretrained `YOLO11n` to `yolo11n.onnx` (~10.5 MB) and execute via `onnxruntime` CPU with explicit `SessionOptions` (`intra_op_num_threads` capped to cgroup vCPU quota, `inter_op_num_threads=1`, `enable_cpu_mem_arena=False`).
- **Licensing Note**: Ultralytics `YOLO11` weights are licensed under **GNU AGPL-3.0**. Full source code and attribution are openly disclosed in this repository per assessment guidelines. For closed-source proprietary commercial deployments without an Ultralytics Enterprise license, Apache-2.0 models (`YOLOX`, `RT-DETR`) can be swapped into the `PersonDetector` Protocol without touching tracking or counting modules.

## ADR-03: `supervision.ByteTrack` With FPS-Adaptive Persistence
- **Context**: Doorway crossings experience brief partial occlusions and confidence dips (`0.18–0.38`) that drop tracks in single-threshold trackers like basic SORT. Meanwhile, hardcoded frame buffers (`35` frames) behave inconsistently across 10 FPS CCTV vs 60 FPS mobile clips.
- **Decision**: Wrap MIT-licensed `supervision.ByteTrack` (two-stage high/low confidence IoU + Kalman association, zero PyTorch dependency) behind `MultiObjectTracker`, computing `lost_track_buffer = max(8, round(1.2 * fps))`.

## ADR-04: Piecewise Segment Intersection + Spatial Hysteresis FSM
- **Context**: Simple 2-frame zero-thickness line checks double-count bounding-box jitter on the boundary and false-count approach-and-turn-back movements. Conversely, multi-frame secant chords miss diagonal crossings near gate posts and false-count U-turns around endpoints.
- **Decision**: Check piecewise consecutive steps `P_{t-1} -> P_t` against finite gate `AB` (`s in [-0.04, 1.04]`) to enter `PendingIn`/`PendingOut`, and confirm the crossing only once signed orthogonal distance crosses `±H` confirmation depth (`H = max(10px, 0.022 * min(W, H_frame))`, border-clamped near frame edges) with `>= 1.4H` orthogonal displacement (`>= 1.35H` depth and `>= 1.8H` displacement for tracks spawning inside the buffer at `t=0`). Flipping `origin_side` upon confirmation prevents duplicates while allowing subsequent opposite-direction exit (`1 IN` then `1 OUT`).

## ADR-05: PyAV (`av`) Canonical Orientation & CFR H.264 Encoding
- **Context**: OpenCV `mp4v` outputs fail to play in HTML5 `<video>` in Chrome/Safari; system `ffmpeg` is not guaranteed on host machines; mobile MP4s often carry `90°/270°` `displaymatrix` metadata, HEVC streams, VFR timestamps, or odd dimensions (`853x480`) that crash `yuv420p`.
- **Decision**: Use self-contained `PyAV` wheels to auto-rotate frames upright on decode, align to even dimensions `<= 1280px`, extract a server-side preview JPEG, and encode strict Constant-Frame-Rate H.264 (`libx264`, `preset=ultrafast`, `yuv420p`, `+faststart`) served via Starlette `FileResponse` (RFC 7233 HTTP `206` Range support).
