"""Hardware resource monitor with safe CPU-only fallbacks (FR-012, NFR-005).

Probes RAM via ``psutil`` (with OS/stdlib fallbacks if ``psutil`` is absent) and
GPU/VRAM via optional ``pynvml`` or ``torch.cuda``. Never crashes on hosts
without NVIDIA drivers or CUDA runtimes, and emits zero network telemetry.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

BYTES_PER_MIB = 1024.0 * 1024.0


class HardwareSnapshot(BaseModel):
    """Point-in-time system RAM and GPU/VRAM snapshot."""

    model_config = ConfigDict(extra="forbid")

    gpu_name: str | None = None
    vram_total_mb: float | None = None
    vram_used_mb: float | None = None
    ram_total_mb: float | None = None
    ram_used_mb: float | None = None
    process_rss_mb: float | None = None
    cuda_available: bool = False


def _probe_ram_psutil() -> tuple[float | None, float | None, float | None]:
    import psutil

    vm = psutil.virtual_memory()
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / BYTES_PER_MIB
    return (
        round(vm.total / BYTES_PER_MIB, 2),
        round(vm.used / BYTES_PER_MIB, 2),
        round(rss_mb, 2),
    )


def _probe_ram_windows_stdlib() -> tuple[float | None, float | None, float | None]:
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    kernel32 = getattr(ctypes, "windll", None)
    if kernel32 is None:
        return None, None, None
    ok = kernel32.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    if not ok:
        return None, None, None
    total_mb = round(status.ullTotalPhys / BYTES_PER_MIB, 2)
    used_mb = round((status.ullTotalPhys - status.ullAvailPhys) / BYTES_PER_MIB, 2)

    rss_mb: float | None = None
    try:
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = kernel32.kernel32.GetCurrentProcess()
        if kernel32.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            rss_mb = round(counters.WorkingSetSize / BYTES_PER_MIB, 2)
    except Exception:
        rss_mb = None

    return total_mb, used_mb, rss_mb


def _probe_ram_proc_meminfo() -> tuple[float | None, float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None, None
    values_kb: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            tokens = parts[1].strip().split()
            if tokens and tokens[0].isdigit():
                values_kb[parts[0].strip()] = int(tokens[0])
    total_kb = values_kb.get("MemTotal")
    avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree"))
    if total_kb is None:
        return None, None, None
    total_mb = round(total_kb / 1024.0, 2)
    used_mb = round((total_kb - (avail_kb or 0)) / 1024.0, 2)

    rss_mb: float | None = None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss_mb = round(usage.ru_maxrss / 1024.0, 2)
    except Exception:
        rss_mb = None
    return total_mb, used_mb, rss_mb


def _probe_ram() -> tuple[float | None, float | None, float | None]:
    try:
        return _probe_ram_psutil()
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            return _probe_ram_windows_stdlib()
        except Exception:
            return None, None, None
    try:
        return _probe_ram_proc_meminfo()
    except Exception:
        return None, None, None


def _probe_gpu_pynvml() -> tuple[str | None, float | None, float | None, bool]:
    import pynvml

    pynvml.nvmlInit()
    try:
        count = pynvml.nvmlDeviceGetCount()
        if count <= 0:
            return None, None, None, False
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        gpu_name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return (
            gpu_name,
            round(mem.total / BYTES_PER_MIB, 2),
            round(mem.used / BYTES_PER_MIB, 2),
            True,
        )
    finally:
        pynvml.nvmlShutdown()


def _probe_gpu_torch() -> tuple[str | None, float | None, float | None, bool]:
    import torch

    if not torch.cuda.is_available():
        return None, None, None, False
    props = torch.cuda.get_device_properties(0)
    allocated_mb = round(torch.cuda.memory_allocated(0) / BYTES_PER_MIB, 2)
    total_mb = round(props.total_memory / BYTES_PER_MIB, 2)
    return str(props.name), total_mb, allocated_mb, True


def _probe_gpu_nvidia_smi() -> tuple[str | None, float | None, float | None, bool]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None, None, False
    proc = subprocess.run(
        [
            smi,
            "--query-gpu=name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=2.0,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None, None, None, False
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        return None, None, None, False
    return parts[0], round(float(parts[1]), 2), round(float(parts[2]), 2), True


def _probe_gpu() -> tuple[str | None, float | None, float | None, bool]:
    try:
        return _probe_gpu_pynvml()
    except Exception:
        pass
    try:
        res = _probe_gpu_torch()
        if res[3]:
            return res
    except Exception:
        pass
    try:
        return _probe_gpu_nvidia_smi()
    except Exception:
        return None, None, None, False


class ResourcePeakTracker:
    """Mutable peak RAM/VRAM tracker supporting both attribute access and tuple unpacking."""

    def __init__(self, monitor: HardwareMonitor) -> None:
        self._monitor = monitor
        self.peak_ram_mb: float | None = None
        self.peak_vram_mb: float | None = None

    def sample(self) -> HardwareSnapshot:
        """Take a point-in-time hardware snapshot and update tracked peak values."""
        snap = self._monitor.probe_hardware()
        ram_val = snap.process_rss_mb if snap.process_rss_mb is not None else snap.ram_used_mb
        if ram_val is not None:
            self.peak_ram_mb = (
                ram_val if self.peak_ram_mb is None else max(self.peak_ram_mb, ram_val)
            )
        if snap.vram_used_mb is not None:
            self.peak_vram_mb = (
                snap.vram_used_mb
                if self.peak_vram_mb is None
                else max(self.peak_vram_mb, snap.vram_used_mb)
            )
        return snap

    def as_tuple(self) -> tuple[float | None, float | None]:
        """Return ``(peak_ram_mb, peak_vram_mb)``."""
        return (self.peak_ram_mb, self.peak_vram_mb)

    def __iter__(self) -> Iterator[float | None]:
        yield self.peak_ram_mb
        yield self.peak_vram_mb

    def __getitem__(self, idx: int) -> float | None:
        return self.as_tuple()[idx]


class HardwareMonitor:
    """Safe cross-platform RAM and GPU/VRAM monitor for offline execution."""

    def __init__(self, *, enable_gpu_probe: bool = True) -> None:
        self.enable_gpu_probe = enable_gpu_probe

    def probe_hardware(self) -> HardwareSnapshot:
        """Probe system RAM and GPU/VRAM without raising on CPU-only hosts."""
        ram_total_mb, ram_used_mb, process_rss_mb = _probe_ram()
        if self.enable_gpu_probe:
            gpu_name, vram_total_mb, vram_used_mb, cuda_available = _probe_gpu()
        else:
            gpu_name, vram_total_mb, vram_used_mb, cuda_available = (None, None, None, False)

        return HardwareSnapshot(
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            vram_used_mb=vram_used_mb,
            ram_total_mb=ram_total_mb,
            ram_used_mb=ram_used_mb,
            process_rss_mb=process_rss_mb,
            cuda_available=cuda_available,
        )

    @contextmanager
    def track_peak_resources(self) -> Iterator[ResourcePeakTracker]:
        """Context manager tracking ``(peak_ram_mb, peak_vram_mb)`` safely across a block."""
        tracker = ResourcePeakTracker(self)
        torch_cuda_reset_done = False
        if self.enable_gpu_probe:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(0)
                    torch_cuda_reset_done = True
            except Exception:
                torch_cuda_reset_done = False

        tracker.sample()
        try:
            yield tracker
        finally:
            tracker.sample()
            if torch_cuda_reset_done:
                try:
                    import torch

                    torch_peak_mb = round(torch.cuda.max_memory_allocated(0) / BYTES_PER_MIB, 2)
                    tracker.peak_vram_mb = (
                        torch_peak_mb
                        if tracker.peak_vram_mb is None
                        else max(tracker.peak_vram_mb, torch_peak_mb)
                    )
                except Exception:
                    pass

    def probe_as_dict(self) -> dict[str, Any]:
        """Convenience JSON-serializable dict representation of ``probe_hardware()``."""
        return self.probe_hardware().model_dump(mode="json")
