from __future__ import annotations

import contextlib
import os
import stat
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

CHUNK_SIZE = 64 * 1024  # 64 KB streaming chunks

# Compatible ISO Base Media File Format (MP4 / QuickTime) major/compatible brands
ALLOWED_FTYP_BRANDS = {
    b"isom",
    b"iso2",
    b"iso4",
    b"iso5",
    b"iso6",
    b"mp41",
    b"mp42",
    b"avc1",
    b"hvc1",
    b"hev1",
    b"M4V ",
    b"M4A ",
    b"qt  ",
    b"dash",
    b"msdh",
    b"msix",
}


class SecurityValidationError(Exception):
    """Base error for upload validation failures."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class PayloadTooLargeError(SecurityValidationError):
    def __init__(self, max_mb: int) -> None:
        super().__init__(
            f"Uploaded file exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
        )


def validate_uuid_id(raw_id: str, label: str = "resource_id") -> str:
    """Strictly validate UUIDv4 identifiers to prevent path traversal."""
    try:
        parsed = uuid.UUID(raw_id, version=4)
    except (ValueError, AttributeError, TypeError) as exc:
        raise SecurityValidationError(f"Invalid {label} format.", status_code=400) from exc
    if str(parsed) != raw_id.lower():
        raise SecurityValidationError(f"Invalid {label} format.", status_code=400)
    return str(parsed)


def ensure_isolated_directory(path: Path) -> Path:
    """Create directory with restrictive owner-only permissions (0700 where supported)."""
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, stat.S_IRWXU)
    return path


def validate_mp4_magic_bytes(header: bytes) -> None:
    """Verify ISO Base Media File Format (MP4) ftyp box signature in initial bytes."""
    if len(header) < 12:
        raise SecurityValidationError(
            "Invalid file: file is empty or too small to be a valid MP4 video.",
            status_code=422,
        )

    # Reject obvious script/executable/archive signatures upfront
    forbidden_prefixes = (b"MZ", b"\x7fELF", b"PK\x03\x04", b"<!DO", b"<htm", b"<scr", b"#!/")
    if header.startswith(forbidden_prefixes):
        raise SecurityValidationError(
            "Invalid file format: uploaded content is not a valid MP4 video container.",
            status_code=415,
        )

    # Standard MP4 files place 'ftyp' at byte offset 4..8 (or after a small Leading 'free'/'wide' box)
    ftyp_offset = header.find(b"ftyp", 0, min(len(header), 64))
    if ftyp_offset < 4:
        raise SecurityValidationError(
            "Invalid video format: missing ISO MP4 'ftyp' signature. Please upload a valid .mp4 file.",
            status_code=415,
        )

    major_brand = header[ftyp_offset + 4 : ftyp_offset + 8]
    # Check major brand or compatible brands inside the ftyp box
    box_end = min(len(header), ftyp_offset + 36)
    brands_slice = header[ftyp_offset + 4 : box_end]
    brand_tokens = {brands_slice[i : i + 4] for i in range(0, len(brands_slice) - 3, 4)}
    if (
        major_brand not in ALLOWED_FTYP_BRANDS
        and not (brand_tokens & ALLOWED_FTYP_BRANDS)
        and not all(32 <= b <= 126 for b in major_brand)
    ):
        raise SecurityValidationError(
            "Unsupported container brand. Please upload a standard MP4 video.",
            status_code=415,
        )


async def save_upload_stream_safely(
    upload: UploadFile,
    dest_path: Path,
    max_bytes: int,
    max_mb: int,
) -> int:
    """
    Stream UploadFile to disk in fixed chunks with immediate size cutoff and magic-byte check.
    Never uses client-provided filename on disk.
    """
    total_bytes = 0
    first_chunk_checked = False
    header_buffer = bytearray()

    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = await upload.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise PayloadTooLargeError(max_mb=max_mb)

                if not first_chunk_checked:
                    header_buffer.extend(chunk[:64])
                    if len(header_buffer) >= 16:
                        validate_mp4_magic_bytes(bytes(header_buffer))
                        first_chunk_checked = True

                out_file.write(chunk)

        if total_bytes == 0:
            raise SecurityValidationError("Uploaded file is empty.", status_code=422)
        if not first_chunk_checked:
            validate_mp4_magic_bytes(bytes(header_buffer))

        return total_bytes
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window rate limiter for expensive upload/inference endpoints."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[client_key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        # Periodic cleanup of stale keys to keep memory bounded
        if len(self._hits) > 2048:
            stale = [k for k, v in self._hits.items() if not v or v[-1] < cutoff]
            for k in stale:
                self._hits.pop(k, None)
        return True


class SecurityHeadersAndRateLimitMiddleware(BaseHTTPMiddleware):
    """Applies enterprise HTTP security headers, pre-multipart size guard, and rate limiting."""

    def __init__(
        self,
        app,
        uploads_per_minute: int = 20,
        max_upload_bytes: int = 50 * 1024 * 1024,
    ) -> None:
        super().__init__(app)
        self.limiter = SlidingWindowRateLimiter(
            max_requests=uploads_per_minute,
            window_seconds=60.0,
        )
        self.max_upload_bytes = max_upload_bytes

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if request.method == "POST" and path.startswith("/api/v1/videos"):
            cl_header = request.headers.get("content-length")
            # Allow 1 MB multipart envelope overhead above max_upload_bytes
            if cl_header and cl_header.isdigit() and int(cl_header) > self.max_upload_bytes + (1024 * 1024):
                max_mb = self.max_upload_bytes // (1024 * 1024)
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Uploaded file exceeds the maximum allowed size of {max_mb} MB."},
                )

        if request.method == "POST" and path.startswith(("/api/v1/videos", "/api/v1/jobs", "/api/v1/reset")):
            forwarded = request.headers.get("x-forwarded-for")
            # Use proxy-appended rightmost entry rather than client-spoofable leftmost value
            client_ip = (
                forwarded.split(",")[-1].strip()
                if forwarded
                else (request.client.host if request.client else "unknown")
            )
            if not self.limiter.allow(client_ip):
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Please wait a moment before starting another video job."
                    },
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

        on_hf_spaces = bool(os.environ.get("SPACE_ID"))
        if not on_hf_spaces:
            response.headers["X-Frame-Options"] = "SAMEORIGIN"
        frame_ancestors = (
            "frame-ancestors 'self' https://huggingface.co https://*.hf.space;"
            if on_hf_spaces
            else "frame-ancestors 'self';"
        )

        if path.startswith("/api/docs") or path.startswith("/api/openapi.json"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; "
                "img-src 'self' data: https://fastapi.tiangolo.com; "
                "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
                "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
                f"connect-src 'self'; {frame_ancestors}"
            )
        else:
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; "
                "img-src 'self' data: blob:; "
                "media-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
                "font-src 'self' https://fonts.gstatic.com; "
                "script-src 'self'; "
                f"connect-src 'self'; {frame_ancestors}"
            )
        return response
