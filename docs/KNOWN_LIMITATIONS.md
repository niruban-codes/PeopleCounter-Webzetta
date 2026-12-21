# Known Limitations & Edge-Case Analysis

In accordance with Section 04 and Section 07 of the assessment specification, this document details the exact behavioral boundaries of the detection, tracking, and counting pipeline and how specific failure modes affect `IN`/`OUT` totals.

## 1. Simultaneous Full-Body Occlusion & Opposite-Direction ID Swaps
- **Mechanism**: `ByteTrack` associates detections across frames using motion (Kalman filter state prediction) and spatial IoU overlap without heavy GPU appearance Re-ID embeddings. If Person A (walking `IN`) and Person B (walking `OUT`) overlap almost completely (`IoU > 0.85`) right inside the hysteresis buffer zone `[-H, +H]`, `ByteTrack` can occasionally swap their active IDs (`ID #1 <-> ID #2`).
- **Effect on Totals**: Because `ID #2` was originally armed on the `+` side (`ARMED_POS`), continuing onto the `+` side after swapping onto Person A looks like a turn-back to the state machine (`0` counts instead of `1 IN, 1 OUT` — an undercount rather than a phantom overcount).
- **Mitigation Implemented**: Lower-body anchor selection (`y_min + 0.85 * h`) reduces vertical overlap on angled cameras, and FPS-scaled `lost_track_buffer` (`1.2s * fps`) maintains Kalman momentum through brief occlusions.

## 2. Prolonged Complete Occlusion (> 1.2 Seconds) Across the Gate
- **Mechanism**: If a person is 100% hidden behind an obstacle (e.g., a pillar or crowd) for longer than `lost_track_buffer` (`~1.2s`, e.g., 36 frames at 30 FPS) *while crossing the boundary*, the original track expires and a new track ID is assigned once they reappear on the destination side.
- **Effect on Totals**: Because the new track ID spawns already beyond `±H` on the destination side without an observed gate intersection, it arms on the destination side without incrementing the counter (`-1` undercount for that individual). Extending `lost_track_buffer` much beyond `1.5s` without visual Re-ID risks false Kalman drift associations onto unrelated bystanders.

## 3. Extreme Low-Angle Perspective & Waist-Down Furniture Occlusion
- **Mechanism**: Our reference point (`(cx, y_min + 0.85 * h)`) targets lower-body ground contact. If a low eye-level camera has a solid counter/desk blocking a person's legs right at the counting line, the detected bounding box shrinks to upper-torso height, shifting the `0.85 * h` anchor upward by ~30–40% of body height.
- **Mitigation Implemented**: Evaluate boundary placement at chest/waist height when configuring the counting line on obstructed low-angle scenes using the interactive first-frame setup canvas.

## 4. Small / Distant Crowds & Low-Light Motion Blur (`YOLO11n` Nano Trade-off)
- **Mechanism**: `YOLO11n` (`640x640` ONNX FP32) is selected for fast CPU inference (`~15–45 ms/frame`) and `< 250 MB` container memory. On wide-angle surveillance footage where pedestrians occupy `< 24px` height or suffer severe dark motion blur, detection recall is lower than larger `YOLO11s` / `YOLO11m` models.
- **Mitigation Implemented**: `MODEL_PATH` is environment-configurable so `yolo11s.onnx` can be dropped in without code changes when deployed on higher-CPU/GPU hosts.

## 5. Single-Instance Ephemeral Storage
- **Mechanism**: Per Section 05 scope (*"Authentication, databases, RTSP integration and production-grade infrastructure are outside the required scope"*), uploaded videos, trajectory caches, and job statuses live in local ephemeral container storage with a 30-minute TTL janitor (`--max-instances=1` on serverless platforms). Container restarts clear prior in-memory sessions.
