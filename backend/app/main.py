from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.core.config import Settings, get_settings
from app.core.security import (
    SecurityHeadersAndRateLimitMiddleware,
    SecurityValidationError,
)
from app.cv.detector import PersonDetector
from app.services.job_manager import JobManager
from app.video.io import VideoFormatError


def create_app(
    settings: Settings | None = None,
    detector: PersonDetector | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager = JobManager(settings=cfg, detector=detector)
        app.state.job_manager = manager

        async def _ttl_cleanup_loop() -> None:
            while True:
                await asyncio.sleep(120)
                await asyncio.to_thread(manager.purge_expired)

        janitor_task = asyncio.create_task(_ttl_cleanup_loop())
        try:
            yield
        finally:
            janitor_task.cancel()
            manager.shutdown()

    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    origins = (
        ["*"]
        if cfg.allowed_origins.strip() == "*"
        else [o.strip() for o in cfg.allowed_origins.split(",") if o.strip()]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.add_middleware(
        SecurityHeadersAndRateLimitMiddleware,
        uploads_per_minute=cfg.rate_limit_uploads_per_min,
        max_upload_bytes=cfg.max_upload_bytes,
    )

    @app.exception_handler(SecurityValidationError)
    async def _handle_security_error(_req: Request, exc: SecurityValidationError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(VideoFormatError)
    async def _handle_video_error(_req: Request, exc: VideoFormatError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    app.include_router(api_router)

    # Serve compiled React SPA static build when present (single-container deployment)
    dist_dir = cfg.frontend_dist_dir
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def _serve_spa(full_path: str):
            if full_path == "api" or full_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "Not found"})
            resolved_dist = dist_dir.resolve()
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(resolved_dist):
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app()
