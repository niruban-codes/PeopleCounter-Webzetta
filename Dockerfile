# syntax=docker/dockerfile:1

# --- Stage 1: Compile React + TypeScript SPA ---
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- Stage 2: Lean Non-Root Python ONNX Runtime Image ---
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PORT=7860

# Minimal shared library required by OpenCV headless on Debian slim (avoids ~250MB Mesa/LLVM from libgl1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged user (UID 1000 compatible with Hugging Face Spaces & enterprise policies)
RUN useradd -m -u 1000 appuser

WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip uninstall -y opencv-python || true && \
    pip install --force-reinstall --no-deps opencv-python-headless==4.11.0.86

COPY --chown=appuser:appuser backend/app ./app
COPY --chown=appuser:appuser backend/models ./models
COPY --chown=appuser:appuser backend/scripts ./scripts
COPY --from=frontend-builder --chown=appuser:appuser /build/frontend/dist /app/frontend/dist

RUN mkdir -p /app/backend/storage && chown -R appuser:appuser /app/backend/storage && chmod 700 /app/backend/storage

USER appuser
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{port}/api/v1/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
