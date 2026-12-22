# People Detection, Tracking & Bidirectional Counting

**Live Hosted Application:** https://peoplecounter-webzetta.salmonground-42e2ddba.eastasia.azurecontainerapps.io  
**Source Code Repository:** https://github.com/niruban-codes/PeopleCounter-Webzetta

Hosted computer vision web application built for the **Webtezza AI Developer Intern Assessment**. Uploads MP4 footage, detects pedestrians via a pretrained **YOLO11n** model on **ONNX Runtime (CPU)**, maintains persistent identities with **ByteTrack** (plus motion-gated static-fixture suppression), and counts completed bidirectional **`IN`** and **`OUT`** crossings across either a **4-corner adjustable doorway zone** (with 360° draggable direction arrow) or an **`A → B` tripwire line**.

---

## 1. Key Capabilities & Assessment Compliance

- **Pretrained YOLO Person Detection (`REQ-01`)**: Runs `YOLO11n` exported to ONNX (`640x640`, FP32) via `onnxruntime` CPU with pre-NMS COCO class `0` (`person`) filtering and cgroup-aware thread/memory tuning (measured peak RSS about 190 MB on a local run).
- **Persistent Multi-Object Tracking (`REQ-02`, `REQ-09`)**: Wraps MIT-licensed `supervision.ByteTrack` with an **FPS-adaptive occlusion buffer** (`lost_track_buffer = max(8, round(1.2 * fps))`) to maintain stable IDs across partial doorway occlusions and variable frame rates (`10–60 FPS`).
- **Interactive Boundary & Direction Configuration (`REQ-03`)**: Server-extracted upright first-frame preview `<canvas>` supporting draggable endpoints `A -> B`, click-and-drag line drawing, presets, explicit numeric `(X1, Y1, X2, Y2)` pixel inputs, and one-click **Flip Entry (`IN`) Direction** with live visual normal arrow and `±H` hysteresis zone overlay.
- **State-Based Bidirectional Crossing Engine (`REQ-06`, `REQ-07`, `REQ-08`)**: Pure-Python domain engine (`backend/app/domain/`) completely decoupled from YOLO, ByteTrack, and FastAPI. Evaluates piecewise trajectory steps against the finite boundary segment and confirms crossings only across an adaptive spatial hysteresis band—eliminating boundary jitter duplicates and approach-and-turn-back false counts while counting `1 IN` + `1 OUT` when the same person enters and later exits.
- **Exact Timeline Synchronization (`REQ-04`)**: Encodes browser-native Constant-Frame-Rate H.264 (`avc1`, `yuv420p`, `+faststart`) via `PyAV` served over RFC 7233 HTTP `206 Partial Content` Range responses. Frontend counters synchronize by integer frame index (`Math.floor(currentTime * fps + 1e-3)`), matching burned-in video HUD counts during playback, pause, and scrubbing alongside final clip totals.
- **Instant Boundary Re-Evaluation & Clean State Reset (`REQ-05`)**: Caches compact per-frame track trajectories per active session so adjusting the counting line or flipping `IN`/`OUT` re-evaluates crossings without re-running YOLO (the video is still re-encoded; re-evaluation time is not benchmarked). Fresh uploads or clicking **Reset State** purge all counters, cached tracks, and temporary files.
- **Enterprise Security & Runtime Telemetry (`REQ-11`, `REQ-12`)**: Streamed upload byte cutoff (`HTTP 413`), ISO BMFF `ftyp` magic-byte verification (`HTTP 415`), auto-rotation of `90°/180°/270°` mobile MP4 `tkhd` matrices, even-dimension `yuv420p` normalization, UUIDv4 `0700` storage isolation, CSP/`nosniff` headers, IP rate limiting, 30-minute TTL janitor, and full runtime processing + hardware telemetry reporting.

---

## 2. System Architecture

```text
PeopleCounter-Webzetta/
├── backend/
│   ├── app/
│   │   ├── core/          # Typed settings, magic-byte/rate-limit security, CPU/RAM telemetry
│   │   ├── domain/        # Pure Python geometry & per-track bidirectional hysteresis FSM
│   │   ├── cv/            # ONNXYOLODetector, SupervisionByteTracker, HUD FrameAnnotator
│   │   ├── video/         # PyAV canonical auto-rotating reader & CFR libx264 MP4 encoder
│   │   ├── services/      # Streaming O(1)-memory pipeline, trajectory cache, job manager
│   │   └── api/           # Strict Pydantic v2 schemas, REST + SSE + HTTP 206 Range routes
│   ├── models/            # Pretrained yolo11n.onnx (~10.5 MB)
│   ├── scripts/           # export_onnx.py & evaluate_clips.py CLI benchmark tool
│   └── tests/             # Unit (synthetic trajectories & CV) + API/Security integration tests
├── frontend/              # React 19 + TypeScript (strict) + Vite SPA
├── docs/                  # ARCHITECTURE.md, TECHNICAL_DECISIONS.md, TESTING_REPORT.md, KNOWN_LIMITATIONS.md
└── Dockerfile             # Multi-stage Node 22 build -> non-root Python 3.12-slim runtime
```

---

## 3. Model, Tracker & Counting Logic Justification

### 3.1 Why `YOLO11n` on ONNX Runtime CPU?
- Compared to `YOLOv8n`, `YOLO11n` reduces parameter count (`2.6M` vs `3.0M`) and FLOPs (`6.5G` vs `8.1G`) while improving COCO `person` recall under partial occlusion and running ~8–10% faster on CPU.
- Running `yolo11n.onnx` via `onnxruntime` instead of shipping full PyTorch avoids the multi-gigabyte PyTorch dependency. Measured peak RSS is `~185–205 MB` locally and `319.2 MB` live on Azure Container Apps (`2 vCPU / 4 GiB RAM`), built and published via GitHub Actions to GHCR.

### 3.2 Why `ByteTrack` With FPS-Adaptive Persistence?
- Doorway crossings often cause detection confidence to dip (`0.18–0.35`) during partial occlusion or shadow transitions. Single-threshold trackers drop the track and assign a new ID mid-crossing, breaking counting state.
- `ByteTrack` performs two-stage association: high-confidence detections (`>= 0.35`) match active tracks first, while lower-confidence detections recover occluded Kalman-predicted tracks second. Scaling `lost_track_buffer = max(8, round(1.2 * fps))` ensures identical `1.2s` temporal persistence across `10 FPS` CCTV and `60 FPS` mobile clips.

### 3.3 Bidirectional Counting Rule (Piecewise Gate + Spatial Hysteresis FSM)
1. **Reference Anchor**: Each bounding box maps to a stateless lower-body anchor $\mathbf{P}_t = (0.5(x_1 + x_2),\ y_1 + 0.85(y_2 - y_1))$, approximating ground-plane foot position while avoiding bottom-border clipping jitter.
2. **Signed Distance & Finite Gate**: Given user boundary $\mathbf{A} \to \mathbf{B}$ and unit entry normal $\hat{\mathbf{n}}$, orthogonal distance is $d(\mathbf{P}_t) = (\mathbf{P}_t - \mathbf{A}) \cdot \hat{\mathbf{n}}$ ($d > 0$ is the `IN` side).
3. **Piecewise Segment Check**: Consecutive observed steps $\mathbf{P}_{t-1} \to \mathbf{P}_t$ are checked for intersection with finite segment $\mathbf{A}\mathbf{B}$ ($s \in [-0.04, 1.04]$). People walking past the infinite extension of the line in adjacent corridors are ignored.
4. **Hysteresis Confirmation Band (`[-H_neg, +H_pos]`)**: Where $H = \max(10\text{ px},\ 0.022 \cdot \min(W, H_{frame}))$ (auto-clamped near frame borders):
   - A track originating on `ARMED_NEG` ($d < -H$) that crosses finite gate $\mathbf{A}\mathbf{B}$ enters `PENDING_IN`.
   - If the person hesitates, jitters on the line, or turns back ($d < 0$), `PENDING_IN` resets to `ARMED_NEG` with **zero false counts**.
   - Once the person advances beyond $+H$ with sufficient net orthogonal displacement ($\ge 1.4 H$), **one `IN` event** is recorded and the track immediately re-arms as `ARMED_POS` with a `0.40s` cooldown (any direction) after each event—preventing duplicate `IN` counts while allowing a subsequent exit back across $-H$ to emit **one `OUT` event**.

---

## 4. Quick Start (Local Development)

### Prerequisites
- **Python 3.12+** and **Node.js 20+** (no external system `ffmpeg` required—`PyAV` bundles self-contained H.264 wheels).

### 1. Backend Setup & Automated Tests
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r backend/requirements.txt pytest pytest-asyncio httpx ruff

# Run lint & automated test suite (pure domain + security + video I/O + ONNX inference)
cd backend
ruff check app tests scripts
pytest -v
```

*(Note: `backend/models/yolo11n.onnx` is pre-exported and included. To regenerate from scratch in an isolated environment with Ultralytics, run `python backend/scripts/export_onnx.py`.)*

### 2. Frontend Build & Full-Stack Single-Port Run
```bash
cd frontend
npm install
npm run build
cd ../backend
uvicorn app.main:app --host 0.0.0.0 --port 7860
```
Open **http://localhost:7860** in Chrome, Edge, Firefox, or Safari.

### 3. Docker Container Run
```bash
docker build -t people-counter-webtezza .
docker run --rm -p 7860:7860 people-counter-webtezza
```

---

## 5. Test Summary, Reference Clip Benchmarks & Hosted Performance

### Automated Verification
- **Unit & Integration Tests:** `30/30` unit tests passing (`pytest tests/unit -v`), `ruff check` clean (`0` issues), React + TypeScript strict build (`tsc -b && vite build`) clean (`0` errors).
- **Live Cloud Verification (`Azure Container Apps — East Asia`):** Verified SPA delivery, CSP/`nosniff` headers, spoofed `.exe` `HTTP 415` rejection, real 720p MP4 upload, YOLO11n + ByteTrack + 4-Corner Zone inference, RFC 7233 `HTTP 206 Partial Content` Range scrubbing, and session reset on the live public URL.

### Reference Clip Results & Hosted Telemetry

| Clip | Boundary Configuration | Expected (Visual) | Actual Output | Processing Time & Environment |
| :--- | :--- | :--- | :--- | :--- |
| `Pedestrian flow_ bottlenecks.mp4` (`10.56s`, `1280x720`, `29.35 FPS`) | **4-Corner Glass EXIT Doorway Zone** `(1050,235)-(1265,240)-(1265,425)-(1050,420)`, `Body Center (50%)`, `OUT` into door | `0 IN, 5 OUT` (`ID 01, 02, 03, 19, 42`) | **`0 IN, 5 OUT`** *(exact match)* | **`12.80s` (`24.22 FPS`)**, `319.2 MB` RSS — **Azure Container Apps** (`Intel Xeon Platinum 8573C`, `2 vCPU`, `4 GiB RAM`) |
| `Pedestrian flow_ bottlenecks.mp4` (`10.56s`, `1280x720`, `29.35 FPS`) | **A → B Floor Tactile Line** `(820,435) → (1265,480)`, `Feet (85%)`, `IN` toward exit | `4 IN, 0 OUT` | **`4 IN, 0 OUT`** *(exact match)* | **`12.48s` (`24.84 FPS`)**, `185.5 MB` RSS — Local (`Intel Core i5-12450H`, 4 ONNX threads) |
| `The CCTV People Demo 2.mp4` (`77.28s`, `1280x720`, `25.0 FPS`) | **4-Corner Angled Shop Doorway** `(1106,720)-(1242,313)-(1268,522)-(1171,720)`, `Body Center (50%)`, `IN` right into shop | Bidirectional shop entries & exits; `0` false tracks on No-Parking sign | **`6 IN, 3 OUT`** (`t=52..68s` verified `3 IN, 3 OUT`); **`0` sign false tracks** | Rainy evening CCTV w/ umbrella occlusions; `origin_bbox` preservation & gradual emergence capture doorway exits while suppressing stationary street sign |

See [docs/TESTING_REPORT.md](docs/TESTING_REPORT.md) for detailed observations and [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) for failure-mode analysis.

*(Note: Per Section 06 guidelines, private reference footage is strictly excluded via `.gitignore` and `.dockerignore` and is never published to the repository.)*

---

## 6. Cloud Deployment Notes

The single-container `Dockerfile` respects `${PORT:-7860}` automatically across cloud providers:
- **Google Cloud Run**:
  ```bash
  gcloud run deploy people-counter --source . --region asia-south1 --allow-unauthenticated --memory 1Gi --cpu 2 --max-instances 1 --no-cpu-throttling
  ```
- **Render / Koyeb (Free Docker Web Service)**: Connect repository with `Dockerfile` runtime; cgroup-aware ONNX thread bounds and `libx264 ultrafast` streaming keep peak RSS `< 250 MB` within 512 MB free-tier memory limits.

---

## 7. Disclosures (AI Tools, Open-Source Libraries & Licensing)

In compliance with Section 05 and Section 07 of the assessment:
- **Custom Code Implemented in This Repository**:
  - Bidirectional Piecewise-Gate + Spatial Hysteresis Finite State Machine (`backend/app/domain/geometry.py`, `backend/app/domain/counting_engine.py`).
  - Canonical auto-rotating MP4 `tkhd` reader, even-dimension normalizer, and Constant-Frame-Rate H.264 streaming pipeline (`backend/app/video/io.py`, `backend/app/services/pipeline.py`).
  - Container-hardened `ONNXYOLODetector` letterbox pre-processing & pre-NMS class-0 post-processing (`backend/app/cv/detector.py`) and HUD `FrameAnnotator` (`backend/app/cv/annotator.py`).
  - FastAPI upload security middleware, trajectory-cached job manager, SSE/Range media endpoints, and React + TypeScript interactive boundary configurator & integer-frame synchronized player (`frontend/src/`).
- **Open-Source Models & Libraries Used**:
  - **Ultralytics `YOLO11n` Pretrained Weights** ([ultralytics](https://github.com/ultralytics/ultralytics), licensed under **GNU AGPL-3.0**) — exported unmodified to `yolo11n.onnx` for person detection.
  - **`onnxruntime`** (MIT), **`supervision` (`ByteTrack`)** (MIT), **`PyAV` (`av`)** (BSD-3-Clause / FFmpeg LGPL/GPLv2+), **`OpenCV`** (Apache-2.0), **`FastAPI` / `Starlette` / `Pydantic`** (MIT), **`React` / `Vite` / `Lucide`** (MIT / ISC).
- **AI Assistance Disclosure**: AI coding assistance (Google Antigravity) was used during architectural review, scaffolding, UI styling, debugging, and unit test generation. All counting rules, state-machine transitions, real-footage evaluations against the reference clips, and live cloud deployments were reviewed, tested, and verified end-to-end (see [docs/TESTING_REPORT.md](docs/TESTING_REPORT.md)).
