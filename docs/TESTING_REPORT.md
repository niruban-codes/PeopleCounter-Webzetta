# Testing Report

## 1. Automated tests (verified)

`ruff check` clean; `pytest`: **26 passed** (unit: counting engine, letterbox, ByteTrack buffer; integration: upload security, rotated MP4, 206 Range, trajectory-cache flip, reset, real `yolo11n.onnx` inference).

Caveat: the counting-engine tests use synthetic trajectories and the end-to-end tests use a synthetic blob detector or one composited pedestrian sprite. They prove the logic, not accuracy on real footage.

ONNX vs PyTorch parity on Ultralytics `bus.jpg`: same person count (4), per-person IoU 0.939 / 0.970 / 0.985 / 0.989. My script asserted min IoU > 0.97 and **failed** on the first box (0.939). Detections agree, but boxes are not pixel-identical. Not investigated further.

## 2. Reference clips: expected vs actual

**Expected counts have NOT been established.** The assessment requires expected-vs-actual for at least two clips. That needs a human to watch each clip and count crossings for a chosen line. Only nine still frames of clip 1 were inspected; that is not enough to count.

| Clip | Line (px) / IN sign | Actual IN | Actual OUT | Expected | Match |
|---|---|---|---|---|---|
| Pedestrian flow_ bottlenecks (10.6s, 29.3fps) | (820,435)-(1265,480), -1 | 4 | 0 | not annotated | NOT TESTED |
| same | (120,460)-(450,460), +1 | 3 | 7 | not annotated | NOT TESTED |
| same | (120,460)-(760,460), +1 | 5 | 8 | not annotated | NOT TESTED |
| The CCTV People Demo 2 (77.3s, 25fps) | (380,380)-(1060,560), +1 | 12 | 9 | not annotated | NOT TESTED |
| People Walking Free Stock Footage (116.6s) | not run | - | - | - | NOT TESTED |

Performance (CPU, i5-12450H, 8 cores): about 10-12 effective FPS; 10.6s clip in about 27-29s; 77s clip in 189s; peak RSS about 186-190 MB.

## 3. Observations on real footage

- **Handheld camera (clip 1):** the frame shifts between stills and the last second is motion-blurred. A fixed line is unreliable here; counts near the line will drift with camera motion.
- **Likely ID churn:** the same track IDs appear with alternating OUT/IN events seconds apart (e.g. ID 7, 83, 99 in the first run), which suggests tracker identity swaps or boundary wobble, not real re-crossings. Not confirmed against the video.
- **Run-to-run sensitivity:** adding leg-occlusion anchor stabilisation and raising hysteresis from 1.8% to 2.2% of frame height changed the wide-line totals from 8 IN / 15 OUT to 5 IN / 8 OUT. Without ground truth, I cannot say this is more accurate, only that it produced fewer events. Those two changes were not tested separately.
- **Clip 1 right-hand doorway:** 4 IN / 0 OUT. People in the stills do walk toward the exit, so the direction looks plausible, but the count is unverified.

## 4. Not yet done

- Manual ground-truth annotation and a real expected-vs-actual table.
- Hosted deployment and live-URL test; Docker image never built or run.
- Demo recording and submission email.
- Browser testing of the React UI (it compiles and is served, but was never driven in a browser).
