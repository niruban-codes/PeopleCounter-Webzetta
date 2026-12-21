# Traceable Requirements Matrix

Authoritative Source: Webtezza AI Developer Intern Assessment (`People Detection, Tracking & Bidirectional Counting`).

| Req ID | Section | Requirement | Implementation Module | Status |
| :--- | :--- | :--- | :--- | :--- |
| `REQ-01` | `03` | Upload short MP4 video & process through pretrained YOLO person detector | `backend/app/api/routes.py`, `backend/app/cv/detector.py` | Planned |
| `REQ-02` | `03` | Display annotated video with bounding boxes, tracking IDs, and visible counting line/zone | `backend/app/cv/annotator.py`, `frontend/src/components/AnnotatedPlayer.tsx` | Planned |
| `REQ-03` | `03` | Evaluator specifies counting boundary & entry (`IN`) direction (interactive canvas + coordinate inputs) | `frontend/src/components/LineConfigurator.tsx`, `backend/app/domain/geometry.py` | Planned |
| `REQ-04` | `03` | Separate `IN` and `OUT` counts updating with video timeline, plus final totals | `frontend/src/components/AnnotatedPlayer.tsx`, `ResultsPanel.tsx` | Planned |
| `REQ-05` | `03` | Fresh video upload resets counters and tracking state completely | `backend/app/services/job_manager.py`, `frontend/src/App.tsx` | Planned |
| `REQ-06` | `04` | Count completed crossings; person entering then exiting contributes `1 IN` and `1 OUT` | `backend/app/domain/counting_engine.py` | Planned |
| `REQ-07` | `04` | Prevent repeated counts when remaining near boundary or briefly disappearing | `backend/app/domain/counting_engine.py`, `backend/app/cv/tracker.py` | Planned |
| `REQ-08` | `04` | Do not count a person approaching boundary and turning back without completing crossing | `backend/app/domain/counting_engine.py` | Planned |
| `REQ-09` | `04` | Reliably handle fast movement, simultaneous crossings, partial occlusion, opposite directions | `backend/app/cv/tracker.py`, `backend/app/domain/counting_engine.py` | Planned |
| `REQ-10` | `04/07` | Document crossing rule, tracking failures, impact on totals, and AI/OSS disclosures | `README.md`, `docs/KNOWN_LIMITATIONS.md` | Planned |
| `REQ-11` | `06` | Support at least MP4 clips up to 15s, 720p, and 25 MB (plus longer/rotated/odd-dim unseen clips) | `backend/app/video/io.py`, `backend/app/core/security.py` | Planned |
| `REQ-12` | `06` | Show processing status, useful errors for invalid files, processing time, and hardware/hosting env | `backend/app/core/telemetry.py`, `frontend/src/components/ResultsPanel.tsx` | Planned |
| `REQ-13` | `06/07` | Accessible hosted web app running real inference; never commit credentials or private reference footage | `Dockerfile`, `.gitignore`, `.dockerignore` | Planned |
