from __future__ import annotations

import struct
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.cv.detector import Detection
from app.domain.models import BoundingBox
from app.main import create_app
from app.video.io import compute_canonical_dimensions


class SyntheticMovingBlobDetector:
    """
    Deterministic detector that locates bright rectangular person-blobs in synthetic test videos,
    allowing fast API + ByteTrack + CountingEngine + H.264 Range integration verification.
    """

    @property
    def model_name(self) -> str:
        return "synthetic-blob-detector"

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= 16 and h >= 30:
                detections.append(
                    Detection(
                        bbox=BoundingBox(float(x), float(y), float(x + w), float(y + h)),
                        confidence=0.92,
                    )
                )
        return detections


def _generate_synthetic_mp4(
    path: Path,
    width: int = 640,
    height: int = 360,
    fps: int = 20,
    num_frames: int = 30,
    rotate_meta: str | None = None,
) -> None:
    """Encode a real H.264 MP4 containing a bright person rectangle walking top -> bottom."""
    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps, 1))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "23"}
        if rotate_meta is not None:
            stream.metadata["rotate"] = rotate_meta

        for idx in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (35, 40, 45)
            # Person blob moving downward across y = height // 2
            cx = width // 2
            y_top = int(30 + (height - 120) * (idx / max(1, num_frames - 1)))
            cv2.rectangle(
                frame,
                (cx - 18, y_top),
                (cx + 18, min(height - 4, y_top + 70)),
                (245, 245, 245),
                -1,
            )
            av_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
            av_frame.pts = idx
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    if rotate_meta == "90":
        # Write authentic ISO 14496-12 tkhd 90-degree CW display matrix (iPhone/Android portrait)
        raw = bytearray(path.read_bytes())
        pos = raw.find(b"tkhd")
        assert pos >= 4
        mat_off = pos + (56 if raw[pos + 4] == 1 else 44)
        raw[mat_off : mat_off + 36] = struct.pack(">9i", 0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30)
        path.write_bytes(bytes(raw))


@pytest.fixture()
def client_and_tmp(tmp_path: Path):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        max_upload_mb=5,
        max_duration_sec=60.0,
        rate_limit_uploads_per_min=100,
    )
    app = create_app(settings=settings, detector=SyntheticMovingBlobDetector())
    with TestClient(app) as client:
        yield client, tmp_path


def test_canonical_even_dimensions_alignment() -> None:
    # Odd cropped dimensions 853x479 must become even 852x478 so yuv420p never crashes
    w, h = compute_canonical_dimensions(853, 479, rotation_degrees=0, max_long_side=1280)
    assert (w, h) == (852, 478)
    assert w % 2 == 0 and h % 2 == 0

    # 4K portrait rotated 90 degrees (3840x2160 raw -> 2160x3840 upright -> scaled to 720x1280)
    pw, ph = compute_canonical_dimensions(3840, 2160, rotation_degrees=90, max_long_side=1280)
    assert (pw, ph) == (720, 1280)


def test_security_rejects_spoofed_exe_and_html_and_empty_uploads(client_and_tmp) -> None:
    client, _ = client_and_tmp

    # 1. Spoofed Windows PE executable renamed to .mp4
    r_exe = client.post(
        "/api/v1/videos",
        files={"file": ("malware.mp4", b"MZ\x90\x00\x03\x00\x00\x00payload_bytes_here", "video/mp4")},
    )
    assert r_exe.status_code == 415
    assert r_exe.headers["X-Content-Type-Options"] == "nosniff"
    assert "Content-Security-Policy" in r_exe.headers

    # 2. Spoofed HTML XSS file
    r_html = client.post(
        "/api/v1/videos",
        files={"file": ("xss.mp4", b"<html><script>alert(1)</script></html>", "video/mp4")},
    )
    assert r_html.status_code == 415

    # 3. Empty file
    r_empty = client.post(
        "/api/v1/videos",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert r_empty.status_code == 422


def test_security_rejects_invalid_uuid_path_traversal(client_and_tmp) -> None:
    client, _ = client_and_tmp
    res = client.get("/api/v1/jobs/not-a-valid-uuid")
    assert res.status_code == 400


def test_rotated_portrait_mp4_is_auto_rotated_upright(client_and_tmp) -> None:
    client, tmp_path = client_and_tmp
    rot_mp4 = tmp_path / "portrait_rot90.mp4"
    _generate_synthetic_mp4(rot_mp4, width=640, height=360, fps=15, num_frames=12, rotate_meta="90")

    with rot_mp4.open("rb") as f:
        res = client.post("/api/v1/videos", files={"file": ("mobile.mp4", f, "video/mp4")})
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["rotation_degrees"] == 90
    assert body["width"] == 360
    assert body["height"] == 640

    # Verify server-generated preview JPEG matches upright 360x640 dimensions
    prev = client.get(body["preview_url"])
    assert prev.status_code == 200
    arr = np.frombuffer(prev.content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    assert (img.shape[1], img.shape[0]) == (360, 640)


def test_end_to_end_job_execution_range_scrubbing_cache_flip_and_reset(client_and_tmp) -> None:
    client, tmp_path = client_and_tmp
    clip_path = tmp_path / "walk_down.mp4"
    _generate_synthetic_mp4(clip_path, width=640, height=360, fps=20, num_frames=30)

    # 1. Upload MP4
    with clip_path.open("rb") as f:
        up = client.post("/api/v1/videos", files={"file": ("walk.mp4", f, "video/mp4")})
    assert up.status_code == 201
    video_id = up.json()["video_id"]

    # 2. Submit counting job with horizontal line at y=180 (direction_sign=+1 -> downward is IN)
    job_res = client.post(
        "/api/v1/jobs",
        json={
            "video_id": video_id,
            "boundary": {
                "p1": {"x": 80.0, "y": 180.0},
                "p2": {"x": 560.0, "y": 180.0},
                "direction_sign": 1,
            },
            "use_cache": True,
        },
    )
    assert job_res.status_code == 202
    job_id = job_res.json()["job_id"]

    # Stream SSE until job completes
    sse_res = client.get(f"/api/v1/jobs/{job_id}/events")
    assert sse_res.status_code == 200

    status_res = client.get(f"/api/v1/jobs/{job_id}")
    assert status_res.status_code == 200
    data = status_res.json()
    assert data["status"] == "COMPLETED", data
    assert data["result"]["total_in"] == 1
    assert data["result"]["total_out"] == 0
    assert data["telemetry"]["used_trajectory_cache"] is False
    assert data["telemetry"]["frames_processed"] == 30
    assert data["telemetry"]["hardware"]["hosting_platform"] != ""

    # 3. Verify RFC 7233 HTTP 206 Partial Content Range response + inline Content-Disposition
    video_url = data["annotated_video_url"]
    range_res = client.get(video_url, headers={"Range": "bytes=0-511"})
    assert range_res.status_code == 206
    assert range_res.headers["accept-ranges"] == "bytes"
    assert range_res.headers["content-range"].startswith("bytes 0-511/")
    assert "inline" in range_res.headers.get("content-disposition", "")
    assert len(range_res.content) == 512

    # 4. Re-run with flipped entry direction (-1) -> uses trajectory cache and counts 0 IN, 1 OUT
    flip_res = client.post(
        "/api/v1/jobs",
        json={
            "video_id": video_id,
            "boundary": {
                "p1": {"x": 80.0, "y": 180.0},
                "p2": {"x": 560.0, "y": 180.0},
                "direction_sign": -1,
            },
            "use_cache": True,
        },
    )
    assert flip_res.status_code == 202
    flip_job_id = flip_res.json()["job_id"]
    client.get(f"/api/v1/jobs/{flip_job_id}/events")
    flip_data = client.get(f"/api/v1/jobs/{flip_job_id}").json()
    assert flip_data["status"] == "COMPLETED"
    assert flip_data["telemetry"]["used_trajectory_cache"] is True
    assert flip_data["result"]["total_in"] == 0
    assert flip_data["result"]["total_out"] == 1

    # 5. Reset session state completely (REQ-05)
    reset_res = client.post("/api/v1/reset", json={"video_id": video_id})
    assert reset_res.status_code == 200
    assert reset_res.json()["removed_sessions"] == 1
    assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404
