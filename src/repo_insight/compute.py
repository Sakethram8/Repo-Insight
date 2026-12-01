# compute.py
"""What this machine can run, and which local model fits it.

    probe_hardware()     GPU (NVIDIA, AMD or Apple unified), RAM, CPUs
    recommend(hardware)  the largest model tier that fits, or None
    estimate_minutes()   how long a run would take at a measured rate

Nothing here is a benchmark: the tiers are a memory fit, and how long a run
actually takes is measured from the model itself once it is loaded
(summarize/local.py: measure_rate).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Of a machine's total RAM, what a model may reasonably use when there is no
# separate GPU (and of Apple's unified memory, what the GPU may take).
CPU_RAM_SHARE = 0.55
UNIFIED_SHARE = 0.65


@dataclass
class Hardware:
    gpu: Optional[str] = None          # GPU name, when there is a usable one
    gpu_memory_mb: int = 0
    unified: bool = False              # Apple silicon: GPU and CPU share memory
    ram_mb: int = 0
    cpus: int = 1

    @property
    def usable_mb(self) -> int:
        """Memory a model may take: GPU memory, a share of unified or of RAM."""
        if self.unified:
            return int(self.ram_mb * UNIFIED_SHARE)
        if self.gpu_memory_mb:
            return self.gpu_memory_mb
        return int(self.ram_mb * CPU_RAM_SHARE)

    def without_gpu(self) -> "Hardware":
        """The same machine with its GPU set aside, for one that cannot run a model."""
        return Hardware(ram_mb=self.ram_mb, cpus=self.cpus)

    def describe(self) -> str:
        if self.gpu and not self.unified:
            where = f"{self.gpu}, {self.gpu_memory_mb / 1024:.0f} GB VRAM"
        elif self.unified:
            where = f"{self.gpu or 'Apple silicon'}, {self.ram_mb / 1024:.0f} GB unified memory"
        else:
            where = f"CPU only, {self.ram_mb / 1024:.0f} GB RAM, {self.cpus} cores"
        return where


@dataclass
class ModelTier:
    """A model size, with how to get it for each runtime."""

    ollama: str                        # tag for `ollama pull`
    label: str
    min_memory_mb: int
    download_gb: float                 # the Ollama tag's size
    gguf_repo: Optional[str] = None    # Hugging Face repo for llama.cpp, when there is one
    gguf_match: str = "q4_k_m"
    gpu_only: bool = False             # too slow to suggest without a GPU


# Largest first. Sizes are the Ollama tags' published sizes; GGUF repos are the
# official Qwen ones (Qwen3-Coder's GGUF is not publicly downloadable, so
# llama.cpp tops out one tier lower unless a model path is configured).
TIERS: tuple[ModelTier, ...] = (
    ModelTier("qwen3-coder:30b", "Qwen3-Coder 30B", 22_000, 19.0, gpu_only=True),
    ModelTier("qwen2.5-coder:14b", "Qwen2.5-Coder 14B", 11_000, 9.0,
              "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", gpu_only=True),
    ModelTier("qwen2.5-coder:7b", "Qwen2.5-Coder 7B", 6_000, 4.7,
              "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", gpu_only=True),
    ModelTier("qwen2.5-coder:3b", "Qwen2.5-Coder 3B", 3_000, 1.9,
              "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF"),
)


def probe_hardware(run: Optional[Callable] = None, which: Optional[Callable] = None,
                   platform: str = sys.platform, sysfs: Optional[Path] = None) -> Hardware:
    """What this machine has. Never raises: anything unreadable is left at zero."""
    run = run or _run
    which = which or shutil.which
    hardware = Hardware(ram_mb=_ram_mb(run, platform), cpus=os.cpu_count() or 1)

    if platform == "darwin":
        machine = (run(["uname", "-m"]) or "").strip()
        if machine == "arm64":
            hardware.unified = True
            hardware.gpu = (run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip() or None
            return hardware

    if which("nvidia-smi"):
        output = run(["nvidia-smi", "--query-gpu=name,memory.total",
                      "--format=csv,noheader,nounits"]) or ""
        best = _largest_gpu(output)
        if best:
            hardware.gpu, hardware.gpu_memory_mb = best
            return hardware
    if which("rocm-smi"):
        output = run(["rocm-smi", "--showmeminfo", "vram", "--json"]) or ""
        total = _rocm_vram_mb(output)
        if total:
            hardware.gpu, hardware.gpu_memory_mb = "AMD GPU", total
            return hardware
    if platform.startswith("linux"):
        total = _sysfs_vram_mb(sysfs or Path("/sys/class/drm"))
        if total:
            hardware.gpu, hardware.gpu_memory_mb = "AMD GPU", total
    return hardware


def recommend(hardware: Hardware, tiers: tuple[ModelTier, ...] = TIERS,
              runtime: str = "ollama") -> Optional[ModelTier]:
    """The largest tier that fits, or None when nothing sensible does."""
    has_gpu = bool(hardware.gpu_memory_mb or hardware.unified)
    for tier in tiers:
        if tier.min_memory_mb > hardware.usable_mb:
            continue
        if tier.gpu_only and not has_gpu:
            continue
        if runtime == "llamacpp" and not tier.gguf_repo:
            continue
        return tier
    return None


def estimate_minutes(input_tokens: int, output_tokens: int, tokens_per_second: float) -> float:
    """How long a run of this size takes at a measured rate.

    Prompt processing is much faster than generation, so counting input tokens
    at the measured generation rate is deliberately pessimistic.
    """
    if tokens_per_second <= 0:
        return float("inf")
    return (input_tokens + output_tokens) / tokens_per_second / 60


def _run(argv: list[str]) -> Optional[str]:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _ram_mb(run: Callable, platform: str) -> int:
    if platform == "darwin":
        output = (run(["sysctl", "-n", "hw.memsize"]) or "").strip()
        return int(int(output) / 1024 / 1024) if output.isdigit() else 0
    if platform.startswith("win"):
        try:
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = Status()
            status.dwLength = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.ullTotalPhys / 1024 / 1024)
        except Exception:
            return 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(int(line.split()[1]) / 1024)
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 / 1024)
    except (ValueError, OSError, AttributeError):
        return 0


def _largest_gpu(output: str) -> Optional[tuple[str, int]]:
    best: Optional[tuple[str, int]] = None
    for line in output.splitlines():
        name, _, memory = line.partition(",")
        memory = memory.strip().split()[0] if memory.strip() else ""
        if not memory.isdigit():
            continue
        if best is None or int(memory) > best[1]:
            best = (name.strip(), int(memory))
    return best


# Below this a "GPU" is an integrated one's carve-out of system memory.
MIN_DISCRETE_MB = 2048


def _sysfs_vram_mb(root: Path) -> int:
    """The largest card the amdgpu driver reports. It publishes VRAM under /sys
    whether or not ROCm is installed, and Ollama and llama.cpp reach such a card
    through Vulkan, so a machine without rocm-smi is not therefore CPU-only."""
    best = 0
    try:
        entries = sorted(root.glob("card*/device/mem_info_vram_total"))
    except OSError:
        return 0
    for entry in entries:
        try:
            best = max(best, int(entry.read_text(encoding="utf-8").strip()) // (1024 * 1024))
        except (OSError, ValueError):
            continue
    return best if best >= MIN_DISCRETE_MB else 0


def _rocm_vram_mb(output: str) -> int:
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return 0
    best = 0
    for card in data.values() if isinstance(data, dict) else []:
        for key, value in (card or {}).items():
            if "vram total memory" in key.lower():
                try:
                    best = max(best, int(int(value) / 1024 / 1024))
                except (TypeError, ValueError):
                    continue
    return best


__all__ = ["Hardware", "ModelTier", "TIERS", "probe_hardware", "recommend", "estimate_minutes"]
