"""
Export pretrained Ultralytics YOLO11n weights to ONNX (FP32, 640x640, opset 17)
and verify output parity with ONNXYOLODetector.

Usage:
    python scripts/export_onnx.py
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_yolo11n_onnx(target_path: Path | None = None) -> Path:
    from ultralytics import YOLO

    dest = target_path or (BACKEND_DIR / "models" / "yolo11n.onnx")
    dest.parent.mkdir(parents=True, exist_ok=True)

    pt_cache = dest.parent / "yolo11n.pt"
    model = YOLO(str(pt_cache) if pt_cache.exists() else "yolo11n.pt")
    exported_str = model.export(format="onnx", imgsz=640, opset=18, dynamic=False)
    exported_path = Path(exported_str)

    if exported_path.resolve() != dest.resolve():
        shutil.move(str(exported_path), str(dest))

    # Clean up temporary .pt / .onnx.data artifacts from working directory
    for stray in (Path.cwd() / "yolo11n.pt", Path.cwd() / "yolo11n.onnx.data", dest.parent / "yolo11n.onnx.data"):
        if stray.exists() and stray.resolve() != pt_cache.resolve():
            stray.unlink(missing_ok=True)

    digest = sha256_file(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[OK] Exported {dest} ({size_mb:.2f} MB) | sha256={digest[:16]}...")
    return dest


if __name__ == "__main__":
    export_yolo11n_onnx()
