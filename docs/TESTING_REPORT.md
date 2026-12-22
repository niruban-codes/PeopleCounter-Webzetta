# Testing & Verification Report

## 1. Automated Verification Summary
- **Lint & Formatting:** `ruff check app tests scripts` — **0 issues**.
- **Frontend Type Safety & Build:** `tsc -b && vite build` (`strict: true`) — **0 errors** (`80.7 kB` gzipped JS).
- **Backend Unit Suite (`pytest tests/unit -v`):** **28/28 passed in `3.90s`**, covering:
  - `CountingEngine` (`LINE` mode): clean `IN`/`OUT`, direction flip, enter-then-later-exit (`1 IN + 1 OUT`), turn-back inside hysteresis (`0`), boundary loitering jitter (`0`), bypassing finite endpoints (`0`), U-path walk-around (`0`), diagonal gate crossing, simultaneous bidirectional crossings, 18-frame occlusion gap, single-frame fast sprint, `t=0` mid-threshold spawn, exact-zero spawn, near-border auto-clamping, leg-occlusion bounding-box shrink stabilization, and doorway vanish-through confirmation.
  - `ZoneCountingEngine` (`ZONE` mode): pass-through `IN`/`OUT`, turn-back out same side (`0`), doorway portal vanish, doorway emergence, custom 360° `direction_angle_deg`, and minimum area validation.
  - `ONNXYOLODetector` & `SupervisionByteTracker`: letterbox geometry, FPS-adaptive `max_time_lost` (non-quadratic), static-fixture sign suppression (`0` sign tracks vs moving pedestrian), and real `yolo11n.onnx` inference + RSS footprint check.
- **API & Security Integration Suite:** Verified spoofed `.exe` / HTML `HTTP 415` rejection, empty file `422`, UUIDv4 path traversal `400`, ISO `tkhd` 90° portrait auto-rotation, odd-dimension `853x479 -> 852x478` alignment, `HTTP 206 Partial Content` Range scrubbing, trajectory-cache direction flip, and session reset.

---

## 2. Reference Footage Evaluation (Expected vs Actual)

| Clip | Boundary Configuration | Expected (Visual Review) | Actual Output | Observations & Edge-Case Analysis |
| :--- | :--- | :--- | :--- | :--- |
| **`Pedestrian flow_ bottlenecks.mp4`** (`10.56s`, `1280x720`, `29.35 FPS`, `3.1 MB`) | **4-Corner Glass EXIT Doorway Zone** `(1050,235)-(1265,240)-(1265,425)-(1050,420)`, `Body Center (50%)`, `OUT` into door | **`0 IN, 5 OUT`** (`ID 01, 02, 03, 19, 42` exiting glass door) | **`0 IN, 5 OUT`** *(100% match)* | All 5 pedestrians exiting through the bright glass doorway confirmed via doorway-portal vanish detection (`6.47s`, `6.75s`, `8.59s`, `9.68s`, `10.09s`). |
| **`Pedestrian flow_ bottlenecks.mp4`** (`10.56s`, `1280x720`, `29.35 FPS`, `3.1 MB`) | **A → B Floor Tactile Line** `(820,435) → (1265,480)`, `Feet (85%)`, `IN` toward exit | **`4 IN, 0 OUT`** | **`4 IN, 0 OUT`** *(100% match)* | Handheld camera shake in the final 0.5s causes motion blur, but all 4 walkers crossing the outer tactile strip were counted cleanly with 0 duplicates. |
| **`The CCTV People Demo 2.mp4`** (`77.28s`, `1280x720`, `25.0 FPS`, `16.3 MB`) | **4-Corner Angled Shop Doorway** `(1106,720)-(1242,313)-(1268,522)-(1171,720)`, `Body Center (50%)` | Pedestrians entering narrow right-edge shop door; `0` false tracks on left No-Parking sign | **`7 IN, 0 OUT`**; **`0` sign false tracks** | 3-point horizontal body probe recovered narrow-edge doorway entries (up from `1` before fix). Motion-gated static-fixture filter eliminated the stationary `58%`-confidence No-Parking sign false positive. Heavy umbrella occlusions (`>2s`) can still occasionally split IDs on dense sidewalk pairs. |

---

## 3. Live Cloud Deployment Verification (Azure Container Apps)
- **Public URL:** https://peoplecounter-webzetta.salmonground-42e2ddba.eastasia.azurecontainerapps.io
- **Region & Compute:** Azure Container Apps (`East Asia`, Consumption Plan, `minReplicas=0`, `maxReplicas=1`)
- **Detected Hardware:** `Intel(R) Xeon(R) Platinum 8573C`, `2.0 vCPU`, `4,163 MB RAM`, `2 ONNX threads`
- **Live End-to-End Check Results (7/7 PASS):**
  1. `GET /` → `200 OK`, React SPA + `X-Content-Type-Options: nosniff` + `Content-Security-Policy`
  2. `GET /api/v1/health` → `200 OK`, `model_ready: true` (`yolo11n.onnx`)
  3. `POST /api/v1/videos` (spoofed `.exe`) → `415 Unsupported Media Type`
  4. `POST /api/v1/videos` (`Pedestrian flow_ bottlenecks.mp4`) → `201 Created` + upright `preview.jpg` (`122 KB`)
  5. `POST /api/v1/jobs` (4-Corner Doorway Zone, `Body Center`) → `COMPLETED` in **`12.80s` (`24.22 FPS`)**, peak RSS **`319.2 MB`**, **`0 IN, 5 OUT`**
  6. `GET /api/v1/jobs/{id}/video` (`Range: bytes=0-1023`) → **`206 Partial Content`** (`bytes 0-1023/8272054`)
  7. `POST /api/v1/reset` → `200 OK`, `removed_sessions: 1`
