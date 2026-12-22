from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path

import psutil


@dataclass(frozen=True)
class HardwareEnvironment:
    """Captured runtime hardware & hosting platform metadata (REQ-12)."""

    hosting_platform: str
    os_platform: str
    cpu_model: str
    logical_cpus: int
    effective_vcpus: float
    total_ram_mb: int
    container_ram_limit_mb: int | None
    onnx_threads_configured: int


def _read_cgroup_vcpu_quota() -> float | None:
    """Detect Linux container CPU limit under cgroup v2 or v1."""
    # cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>"
    cg_v2 = Path("/sys/fs/cgroup/cpu.max")
    if cg_v2.exists():
        try:
            parts = cg_v2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return round(quota / period, 2)
        except (OSError, ValueError):
            pass

    # cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    cg_q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    cg_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if cg_q.exists() and cg_p.exists():
        try:
            quota = int(cg_q.read_text(encoding="utf-8").strip())
            period = int(cg_p.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return round(quota / period, 2)
        except (OSError, ValueError):
            pass
    return None


def _read_cgroup_ram_limit_mb() -> int | None:
    """Detect Linux container RAM limit under cgroup v2 or v1."""
    for candidate in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(candidate)
        if p.exists():
            try:
                raw = p.read_text(encoding="utf-8").strip()
                if raw != "max":
                    val = int(raw)
                    # Ignore unlimited sentinel values (> 1 TB)
                    if 0 < val < (1 << 40):
                        return int(val // (1024 * 1024))
            except (OSError, ValueError):
                pass
    return None


def _detect_hosting_platform() -> str:
    if os.environ.get("CONTAINER_APP_NAME"):
        return f"Azure Container Apps ({os.environ.get('CONTAINER_APP_NAME')})"
    if os.environ.get("WEBSITE_SITE_NAME"):
        return f"Azure App Service ({os.environ.get('WEBSITE_SITE_NAME')})"
    if os.environ.get("K_SERVICE"):
        return "Google Cloud Run"
    if os.environ.get("SPACE_ID"):
        return f"Hugging Face Spaces ({os.environ.get('SPACE_ID')})"
    if os.environ.get("RENDER_SERVICE_ID") or os.environ.get("RENDER"):
        return "Render Cloud"
    if os.environ.get("KOYEB_SERVICE_NAME"):
        return "Koyeb Serverless"
    if os.environ.get("RAILWAY_ENVIRONMENT"):
        return "Railway Cloud"
    if Path("/.dockerenv").exists():
        return "Docker Container"
    return f"Local Workstation ({platform.system()})"


def _detect_cpu_model() -> str:
    # Linux /proc/cpuinfo provides clean human-readable model string
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    proc = platform.processor() or platform.machine() or "CPU"
    return proc.strip()


def compute_optimal_onnx_threads(configured_override: int = 0) -> int:
    """Bound ONNX intra-op threads to cgroup quota / P-core count to prevent thread contention."""
    if configured_override > 0:
        return configured_override
    quota = _read_cgroup_vcpu_quota()
    logical = os.cpu_count() or 2
    if quota is not None:
        return max(1, min(4, int(round(quota))))
    return max(1, min(4, logical // 2 if logical >= 4 else logical))


def probe_hardware_environment(configured_onnx_threads: int = 0) -> HardwareEnvironment:
    logical = os.cpu_count() or 1
    quota = _read_cgroup_vcpu_quota()
    effective_vcpus = quota if quota is not None else float(logical)
    vm = psutil.virtual_memory()
    total_ram_mb = int(vm.total // (1024 * 1024))
    container_ram_mb = _read_cgroup_ram_limit_mb()
    threads = compute_optimal_onnx_threads(configured_onnx_threads)

    return HardwareEnvironment(
        hosting_platform=_detect_hosting_platform(),
        os_platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_model=_detect_cpu_model(),
        logical_cpus=logical,
        effective_vcpus=effective_vcpus,
        total_ram_mb=container_ram_mb if container_ram_mb else total_ram_mb,
        container_ram_limit_mb=container_ram_mb,
        onnx_threads_configured=threads,
    )


def current_process_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
