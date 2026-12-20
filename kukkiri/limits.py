
from __future__ import annotations

import os
import threading
import time

GPU_MEMORY_ENV = "KUKKIRI_GPU_MEMORY_GB"
RAM_ENV = "KUKKIRI_RAM_GB"
GPU_TIME_ENV = "KUKKIRI_GPU_TIME"
MIN_GPU_MEMORY_GB = 8
MIN_RAM_GB = 16
MIN_GPU_TIME = 10
NON_TORCH_GB = 1.5
RAM_OVERHEAD_GB = 6


def _num(env: str) -> float:
    try:
        return float(os.environ.get(env) or 0)
    except ValueError:
        return 0.0


def gpu_memory_cap() -> float:
    return _num(GPU_MEMORY_ENV)


def torch_share(cap_gb: float) -> float:
    return max(cap_gb - NON_TORCH_GB, cap_gb / 2)


def gpu_gb(total_gb: float) -> float:
    cap = _num(GPU_MEMORY_ENV)
    return min(total_gb, cap) if cap > 0 else total_gb


def ram_gb(total_gb: float | None) -> float | None:
    cap = _num(RAM_ENV)
    if cap <= 0:
        return total_gb
    return cap if total_gb is None else min(total_gb, cap)


def gpu_time() -> float:
    pct = _num(GPU_TIME_ENV) or 100.0
    return min(100.0, max(MIN_GPU_TIME, pct)) / 100.0


def any_set() -> bool:
    return _num(GPU_MEMORY_ENV) > 0 or _num(RAM_ENV) > 0 or gpu_time() < 1.0


_APPLIED = []


def apply() -> None:
    if _APPLIED:
        return
    _APPLIED.append(True)
    cap = _num(GPU_MEMORY_ENV)
    if cap > 0:
        import torch

        os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
        os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", f"{min(2.0, max(1.0, cap / 8)):.1f}")
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            total = torch.cuda.get_device_properties(dev).total_memory
            cap = torch_share(cap)
            if cap * 2**30 < total:
                torch.cuda.set_per_process_memory_fraction(cap * 2**30 / total, dev)
    if any_set():
        try:
            if os.name == "nt":
                import ctypes

                k32 = ctypes.WinDLL("kernel32")
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
            else:
                os.nice(5)
        except (OSError, AttributeError):
            pass


MAX_REST_S = 60.0
_gate = threading.Lock()
_lock = threading.Lock()
_state = {"debt": 0.0, "paused": 0.0, "tick": None}


def _settle() -> float:
    with _lock:
        now = time.monotonic()
        if _state["tick"] is not None and now - _state["tick"] > 3.0:
            _state["paused"] += now - _state["tick"] - 0.5
        _state["tick"] = now
        return _state["paused"]


def _clock() -> None:
    while True:
        time.sleep(0.5)
        _settle()


def _pay(seconds: float) -> None:
    nap = min(seconds, MAX_REST_S)
    time.sleep(nap)
    with _lock:
        _state["debt"] = max(0.0, _state["debt"] - nap)


def begin():
    if gpu_time() >= 1.0:
        return None
    with _lock:
        start_clock = _state["tick"] is None
        if start_clock:
            _state["tick"] = time.monotonic()
    if start_clock:
        threading.Thread(target=_clock, daemon=True, name="kukkiri-gpu-time").start()
    _gate.acquire()
    try:
        while _state["debt"] > 0:
            _pay(_state["debt"])
        return time.monotonic(), _settle()
    except BaseException:
        _gate.release()
        raise


def end(token) -> None:
    if token is None:
        return
    try:
        t0, paused0 = token
        worked = max(0.0, time.monotonic() - t0 - (_settle() - paused0))
        with _lock:
            _state["debt"] += worked * (1.0 / gpu_time() - 1.0)
        _pay(_state["debt"])
    finally:
        _gate.release()


def ram_pin_budget() -> int | None:
    cap = _num(RAM_ENV)
    return None if cap <= 0 else max(0, int((cap - RAM_OVERHEAD_GB) * 2**30))


def apple_budget(recommended: int, mlx: bool, physical: int | None = None, frame_bytes: int = 0) -> tuple[int, int]:
    """Return the process-wide Metal ceiling and the MLX target within it, in bytes."""
    gib = 1 << 30
    total = min(recommended, int(gpu_gb(recommended / gib) * gib))
    ram = ram_gb(physical / gib if physical else None)
    if ram is not None:
        total = min(total, int((ram - RAM_OVERHEAD_GB) * gib) - frame_bytes)
    if total <= 0:
        raise ValueError("No room left for Metal after reserving the video frame window")
    if not mlx:
        return total, 0
    if total < MIN_GPU_MEMORY_GB * gib:
        raise ValueError("kiyo-ltx needs at least 8 GiB of available Metal working set")
    reserve = min(5 * gib, max(2 * gib, total // 4))
    return total, total - reserve


def configure_apple(mlx: bool, frame_bytes: int = 0) -> None:
    import sys
    import torch

    recommended = torch.mps.recommended_max_memory()
    physical = None
    if mlx:
        import mlx.core as mx

        physical = mx.device_info()["memory_size"]
    total, mlx_target = apple_budget(recommended, mlx, physical, frame_bytes)
    # MPS counts Metal driver allocations from MLX against this watermark too.
    torch.mps.set_per_process_memory_fraction(total / recommended)
    os.environ.setdefault("KUKKIRI_PRIMARY_BATCH", "1")
    os.environ.setdefault("KUKKIRI_FRAME_BUDGET_GB", "1")
    if mlx:
        mx.set_memory_limit(mlx_target)
        mx.set_cache_limit(min(512 << 20, mlx_target // 16))
    if frame_bytes or not mlx:
        detail = f" (includes MLX target {mlx_target / 2**30:.1f} GiB)" if mlx else ""
        print(f"Metal process budget: {total / 2**30:.1f} GiB{detail}", file=sys.stderr)
