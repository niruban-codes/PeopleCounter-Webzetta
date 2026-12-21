from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _build_pedestrian_crossing_mp4(
    output_path: Path,
    person_sprite_bgr: np.ndarray,
    width: int = 960,
    height: int = 540,
    fps: int = 15,
    num_frames: int = 36,
) -> None:
    """
    Create a realistic test MP4 by compositing an authentic photographic pedestrian
    walking steadily across a vertical counting gate x = 480 (left -> right).
    """
    sh, sw = person_sprite_bgr.shape[:2]
    target_h = 220
    target_w = max(40, int(round(sw * (target_h / float(sh)))))
    sprite = cv2.resize(person_sprite_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    with av.open(str(output_path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps, 1))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "21"}

        for idx in range(num_frames):
            bg = np.full((height, width, 3), (175, 180, 185), dtype=np.uint8)
            # Subtle floor gradient so YOLO recognizes natural ground context
            bg[height // 2 :, :] = (135, 140, 145)
            cx = int(round(200 + 540 * (idx / float(num_frames - 1))))
            x0 = max(0, min(width - target_w, cx - target_w // 2))
            y0 = height - target_h - 40
            bg[y0 : y0 + target_h, x0 : x0 + target_w] = sprite

            av_frame = av.VideoFrame.from_ndarray(bg, format="bgr24")
            av_frame.pts = idx
            for pkt in stream.encode(av_frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_fullstack_spa_routes_and_real_yolo11n_pipeline(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        rate_limit_uploads_per_min=100,
    )
    # No mock detector passed -> uses the real production ONNXYOLODetector (yolo11n.onnx)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # 1. Verify SPA index.html and health endpoint
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert '<div id="root"></div>' in root_res.text

        health = client.get("/api/v1/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["model_ready"] is True
        assert h_body["model_path"] == "yolo11n.onnx"

        # 2. If local dev asset bus.jpg exists in .venv-export, verify real pedestrian video count
        bus_candidates = list(
            Path(__file__)
            .resolve()
            .parents[3]
            .glob(".venv-export/Lib/site-packages/ultralytics/assets/bus.jpg")
        )
        if not bus_candidates:
            return

        bus_img = cv2.imread(str(bus_candidates[0]))
        assert bus_img is not None
        # Crop leftmost standing pedestrian from bus.jpg (x: 45..250, y: 385..905)
        person_crop = bus_img[385:905, 45:250]

        clip_path = tmp_path / "real_person_walk.mp4"
        _build_pedestrian_crossing_mp4(clip_path, person_crop)

        with clip_path.open("rb") as f:
            up = client.post("/api/v1/videos", files={"file": ("pedestrian.mp4", f, "video/mp4")})
        assert up.status_code == 201
        vid_id = up.json()["video_id"]

        # Vertical gate at x = 480 from y = 60 to y = 520.
        # Tangent = (0, +1) -> base normal (-ty, tx) = (-1, 0) (points LEFT).
        # Person walks LEFT -> RIGHT (+x), so with direction_sign = -1 (+x is IN), expect 1 IN, 0 OUT!
        job_res = client.post(
            "/api/v1/jobs",
            json={
                "video_id": vid_id,
                "boundary": {
                    "p1": {"x": 480.0, "y": 60.0},
                    "p2": {"x": 480.0, "y": 520.0},
                    "direction_sign": -1,
                },
                "use_cache": True,
            },
        )
        assert job_res.status_code == 202
        jid = job_res.json()["job_id"]
        client.get(f"/api/v1/jobs/{jid}/events")

        final = client.get(f"/api/v1/jobs/{jid}").json()
        assert final["status"] == "COMPLETED", final
        assert final["result"]["total_in"] == 1
        assert final["result"]["total_out"] == 0
        assert "yolo11n" in final["telemetry"]["detector_model"]
