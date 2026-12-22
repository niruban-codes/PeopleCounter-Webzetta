from __future__ import annotations

import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np


class VideoFormatError(Exception):
    """Raised when an uploaded MP4 is corrupt, has no video track, or violates bounds."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    width: int
    height: int
    raw_width: int
    raw_height: int
    rotation_degrees: int
    fps: float
    duration_sec: float
    estimated_frames: int
    codec_name: str


def _parse_tkhd_rotation_from_chunk(chunk: bytes) -> int:
    """Parse ISO 14496-12 tkhd 3x3 fixed-point display matrix for mobile 90/180/270 rotation."""
    idx = 0
    while True:
        pos = chunk.find(b"tkhd", idx)
        if pos < 4 or pos + 8 > len(chunk):
            break
        version = chunk[pos + 4]
        mat_off = pos + (56 if version == 1 else 44)
        if mat_off + 44 <= len(chunk):
            matrix = struct.unpack(">9i", chunk[mat_off : mat_off + 36])
            w_fp, h_fp = struct.unpack(">2I", chunk[mat_off + 36 : mat_off + 44])
            a, b = matrix[0] / 65536.0, matrix[1] / 65536.0
            if w_fp > 0 and h_fp > 0 and (abs(a) > 1e-4 or abs(b) > 1e-4):
                deg = int(round(math.degrees(math.atan2(b, a)))) % 360
                if deg in (90, 180, 270):
                    return deg
        idx = pos + 4
    return 0


def _extract_rotation_degrees(video_path: Path, stream: av.video.stream.VideoStream) -> int:
    """
    Inspect stream metadata tags, OpenCV FFmpeg orientation metadata, and ISO MP4 tkhd
    display matrices to detect 90 / 180 / 270 degree mobile video rotation reliably.
    """
    rot_tag = stream.metadata.get("rotate")
    if rot_tag:
        try:
            deg = int(float(rot_tag)) % 360
            if deg in (90, 180, 270):
                return deg
        except ValueError:
            pass

    cap = cv2.VideoCapture(str(video_path))
    try:
        if cap.isOpened():
            meta_deg = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360
            if meta_deg in (90, 180, 270):
                return meta_deg
    finally:
        cap.release()

    try:
        size = video_path.stat().st_size
        window = 2 * 1024 * 1024
        with video_path.open("rb") as f:
            head = f.read(min(size, window))
            deg = _parse_tkhd_rotation_from_chunk(head)
            if deg in (90, 180, 270):
                return deg
            if size > window:
                f.seek(max(0, size - window))
                tail = f.read(window)
                deg = _parse_tkhd_rotation_from_chunk(tail)
                if deg in (90, 180, 270):
                    return deg
    except OSError:
        pass
    return 0


def _apply_rotation(frame_bgr: np.ndarray, rotation_degrees: int) -> np.ndarray:
    if rotation_degrees == 90:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    if rotation_degrees == 180:
        return cv2.rotate(frame_bgr, cv2.ROTATE_180)
    if rotation_degrees == 270:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame_bgr


def compute_canonical_dimensions(
    raw_width: int,
    raw_height: int,
    rotation_degrees: int,
    max_long_side: int = 1280,
) -> tuple[int, int]:
    """
    Compute upright, aspect-preserving, even-integer (width, height) dimensions
    compatible with libx264 yuv420p encoding and bounded by max_long_side.
    """
    upright_w, upright_h = (raw_height, raw_width) if rotation_degrees in (90, 270) else (raw_width, raw_height)
    long_side = max(upright_w, upright_h)
    if long_side > max_long_side:
        scale = max_long_side / float(long_side)
        upright_w = int(round(upright_w * scale))
        upright_h = int(round(upright_h * scale))

    # Align to even pixel dimensions >= 2 so yuv420p never crashes
    even_w = max(2, upright_w & ~1)
    even_h = max(2, upright_h & ~1)
    return even_w, even_h


def _normalize_frame(
    frame_bgr: np.ndarray,
    rotation_degrees: int,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    upright = _apply_rotation(frame_bgr, rotation_degrees)
    h, w = upright.shape[:2]
    if w != target_width or h != target_height:
        interp = cv2.INTER_AREA if (target_width < w or target_height < h) else cv2.INTER_LINEAR
        upright = cv2.resize(upright, (target_width, target_height), interpolation=interp)
    return upright


def _resolve_fps(stream: av.video.stream.VideoStream) -> float:
    for rate in (stream.average_rate, stream.guessed_rate, stream.base_rate):
        if rate is not None and float(rate) > 0:
            fps_val = float(rate)
            if 1.0 <= fps_val <= 240.0:
                return round(fps_val, 3)
    return 30.0


def probe_and_extract_preview(
    video_path: Path,
    preview_jpeg_path: Path,
    max_duration_sec: float = 180.0,
    max_frames: int = 5400,
    max_long_side: int = 1280,
) -> VideoMetadata:
    """
    Validate container, extract canonical metadata, verify safety bounds,
    and save an upright first-frame JPEG for the setup canvas (supports HEVC & rotated inputs).
    """
    try:
        container = av.open(str(video_path), mode="r")
    except Exception as exc:
        raise VideoFormatError(
            "Unable to decode video container. The MP4 file appears corrupted or unsupported."
        ) from exc

    with container:
        if not container.streams.video:
            raise VideoFormatError("Uploaded MP4 file contains no video track.")

        stream = container.streams.video[0]
        raw_w = int(stream.codec_context.width or 0)
        raw_h = int(stream.codec_context.height or 0)
        if raw_w < 32 or raw_h < 32:
            raise VideoFormatError(
                f"Video resolution ({raw_w}x{raw_h}) is invalid or too small for person detection."
            )

        rotation = _extract_rotation_degrees(video_path, stream)
        canon_w, canon_h = compute_canonical_dimensions(raw_w, raw_h, rotation, max_long_side=max_long_side)
        fps = _resolve_fps(stream)

        # Resolve duration from stream or container
        duration_sec = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration_sec = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_sec = float(container.duration) / float(av.time_base)

        if duration_sec > max_duration_sec + 0.5:
            raise VideoFormatError(
                f"Video duration ({duration_sec:.1f}s) exceeds maximum allowed duration ({max_duration_sec:.0f}s)."
            )

        estimated_frames = int(stream.frames) if stream.frames and stream.frames > 0 else 0
        if estimated_frames == 0 and duration_sec > 0:
            estimated_frames = max(1, int(round(duration_sec * fps)))

        if estimated_frames > max_frames:
            raise VideoFormatError(
                f"Video frame count ({estimated_frames}) exceeds safety limit ({max_frames} frames)."
            )

        codec_name = stream.codec_context.name or "unknown"

        # Decode representative upright preview JPEG, skipping black fade-in / intro title cards
        preview_bgr: np.ndarray | None = None
        best_score = -1.0
        max_probe_frames = min(max(15, int(round(fps * 5.0))), 160)
        try:
            for idx, frame in enumerate(container.decode(stream)):
                bgr = frame.to_ndarray(format="bgr24")
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                mean_luma = float(gray.mean())
                std_luma = float(gray.std())
                score = mean_luma + std_luma
                if score > best_score:
                    best_score = score
                    preview_bgr = bgr
                # Accept immediately once a well-lit, non-blank scene frame is reached
                if mean_luma >= 28.0 and std_luma >= 20.0:
                    preview_bgr = bgr
                    break
                if idx + 1 >= max_probe_frames:
                    break
        except Exception as exc:
            raise VideoFormatError("Failed to decode video frames. The video stream may be corrupted.") from exc

        if preview_bgr is None:
            raise VideoFormatError("Uploaded video contains zero decodable frames.")

        canon_first = _normalize_frame(preview_bgr, rotation, canon_w, canon_h)
        ok = cv2.imwrite(
            str(preview_jpeg_path),
            canon_first,
            [int(cv2.IMWRITE_JPEG_QUALITY), 88],
        )
        if not ok:
            raise VideoFormatError("Failed to generate preview image from uploaded video.")

        return VideoMetadata(
            width=canon_w,
            height=canon_h,
            raw_width=raw_w,
            raw_height=raw_h,
            rotation_degrees=rotation,
            fps=fps,
            duration_sec=round(duration_sec, 3),
            estimated_frames=estimated_frames,
            codec_name=codec_name,
        )


def iter_canonical_frames(
    video_path: Path,
    metadata: VideoMetadata,
    max_frames: int = 5400,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream upright, even-dimension BGR frames in O(1) memory."""
    with av.open(str(video_path), mode="r") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for idx, frame in enumerate(container.decode(stream)):
            if idx >= max_frames:
                raise VideoFormatError(f"Video exceeded maximum frame safety limit ({max_frames} frames).")
            bgr = frame.to_ndarray(format="bgr24")
            norm = _normalize_frame(
                bgr,
                metadata.rotation_degrees,
                metadata.width,
                metadata.height,
            )
            yield idx, norm


class CFRH264VideoWriter:
    """
    Browser-native H.264 (avc1 / yuv420p / +faststart) Constant-Frame-Rate MP4 encoder.
    Uses preset='ultrafast' to avoid libx264's 40-frame lookahead RAM buffer on constrained cloud containers.
    """

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float,
        crf: int = 26,
    ) -> None:
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"H.264 yuv420p requires even dimensions, got {width}x{height}.")
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps_rate = Fraction(max(1000, int(round(fps * 1000))), 1000)
        self.crf = crf
        self._container: av.container.OutputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._frame_idx = 0

    def __enter__(self) -> CFRH264VideoWriter:
        self._container = av.open(
            str(self.output_path),
            mode="w",
            format="mp4",
            options={"movflags": "+faststart"},
        )
        stream = self._container.add_stream("libx264", rate=self.fps_rate)
        stream.width = self.width
        stream.height = self.height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1) / self.fps_rate
        stream.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "crf": str(self.crf),
        }
        self._stream = stream
        self._frame_idx = 0
        return self

    def write_frame(self, frame_bgr: np.ndarray) -> None:
        if self._container is None or self._stream is None:
            raise RuntimeError("CFRH264VideoWriter must be used inside a 'with' context.")
        # OpenCV AVX2 BGR->YUV420P bypasses PyAV's slower software swscale color conversion
        yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV_I420)
        av_frame = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
        av_frame.pts = self._frame_idx
        for packet in self._stream.encode(av_frame):
            self._container.mux(packet)
        self._frame_idx += 1

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if exc_type is None and self._container is not None and self._stream is not None:
                for packet in self._stream.encode():
                    self._container.mux(packet)
        finally:
            if self._container is not None:
                self._container.close()
            self._container = None
            self._stream = None
