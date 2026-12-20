from __future__ import annotations

import json
import os
import sys
import threading
import time

_lock = threading.Lock()
forward = None
ltx_seconds: list[float] = []
pinned = {"bytes": 0, "refused": False}


def write_json(obj: dict) -> None:
    with _lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def _gb(n: float) -> str:
    return f"{n / 2**30:.1f}"


def ram_bytes() -> tuple[int | None, int | None]:
    if sys.platform == "darwin":
        try:
            import psutil

            memory = psutil.virtual_memory()
            return memory.available, memory.total
        except (ImportError, OSError):
            return None, None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
                (f, ctypes.c_ulonglong) for f in ("total", "avail", "a", "b", "c", "d", "e")]

        m = MemStatus()
        m.dwLength = ctypes.sizeof(m)
        return (m.avail, m.total) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else (None, None)
    try:
        info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
        return int(info["MemAvailable"].split()[0]) * 1024, int(info["MemTotal"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return None, None


def _system_memory() -> list[str]:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
                (f, ctypes.c_ulonglong) for f in ("total", "avail", "commit_total", "commit_avail", "virt_total",
                                                  "virt_avail", "ext")]

        class ProcMem(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (f, ctypes.c_size_t) for f in ("peak_ws", "ws", "qpp", "qp", "qnpp", "qnp", "pagefile", "peak_pagefile",
                                               "private")]

        m = MemStatus()
        m.dwLength = ctypes.sizeof(m)
        p = ProcMem()
        p.cb = ctypes.sizeof(p)
        out = []
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            out.append(f"RAM free {_gb(m.avail)}/{_gb(m.total)} GB, commit free {_gb(m.commit_avail)}/{_gb(m.commit_total)} GB")
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), ctypes.sizeof(p)):
            out.append(f"process RAM {_gb(p.ws)} GB, private {_gb(p.private)} GB")
        return out
    try:
        info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
        kb = lambda k: int(info[k].split()[0]) * 1024
        out = [f"RAM free {_gb(kb('MemAvailable'))}/{_gb(kb('MemTotal'))} GB"]
        status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
        out.append(f"process RAM {_gb(int(status['VmRSS'].split()[0]) * 1024)} GB")
        return out
    except (OSError, KeyError, ValueError):
        return []


def sample() -> str:
    parts = []
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            alloc, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            free, total = torch.cuda.mem_get_info()
            gpu = (f"GPU torch {_gb(alloc)} GB used, {_gb(reserved)} GB held; card {_gb(total - free)}/{_gb(total)} GB in use "
                   f"({_gb(max(0, total - free - reserved))} GB not torch's)")
            if reserved > total or free < 0.3 * 2**30:
                gpu += ", CARD FULL: on Windows the rest spills into system RAM (slow)"
            parts.append(gpu)
    except Exception:
        pass
    parts += _system_memory()
    if pinned["bytes"]:
        parts.append(f"model in locked RAM {_gb(pinned['bytes'])} GB" + (f" ({pinned['refused']})" if pinned["refused"] else ""))
    if ltx_seconds:
        t = list(ltx_seconds)
        ltx_seconds.clear()
        parts.append(f"LTX clips {len(t)}, {sum(t) / len(t):.1f} s each, slowest {max(t):.1f} s")
    return " | ".join(parts)


def report(where: str) -> None:
    line = f"health: {where} | {sample()}"
    try:
        print("\n" + line, file=sys.stderr, flush=True)
    except (OSError, ValueError, AttributeError):
        pass
    if forward is not None:
        forward(line)


_progress = {"stage": "starting", "done": 0, "total": 0, "since": time.time()}
_beat: list = []
_stop = threading.Event()


def set_progress(stage: str, done: int = 0, total: int = 0) -> None:
    if (stage, done) != (_progress["stage"], _progress["done"]):
        _progress.update(stage=stage, done=done, total=total, since=time.time())


def start_heartbeat() -> None:
    every = float(os.environ.get("KUKKIRI_HEALTH_S", "300"))
    if _beat or every <= 0:
        return

    def run() -> None:
        last = (None, 0, time.time())
        while not _stop.wait(every):
            p, now = dict(_progress), time.time()
            where = p["stage"] + (f" {p['done']} of {p['total']}" if p["total"] else "")
            if last[0] == p["stage"] and p["done"] > last[1]:
                where += f", {(p['done'] - last[1]) / (now - last[2]):.1f} per second since the last line"
            idle = now - p["since"]
            if idle > every * 0.9:
                where += f", no visible progress for {idle / 60:.1f} min"
            last = (p["stage"], p["done"], now)
            report(where)

    _beat.append(threading.Thread(target=run, daemon=True, name="kukkiri-heartbeat"))
    _beat[0].start()


_hide: list[tuple[str, str]] = []


def hide_names(names, kind: str = "video") -> None:
    for name in names:
        name = str(name)
        if len(name) > 3 and all(name != t for t, _ in _hide):
            _hide.append((name, f"<{kind} {sum(r.startswith(f'<{kind}') for _, r in _hide) + 1}>"))
            if "\\" in name:
                _hide.append((name.replace("\\", "/"), _hide[-1][1]))
    _hide.sort(key=lambda p: -len(p[0]))


def _scrub(s: str) -> str:
    for text, repl in _hide:
        s = s.replace(text, repl)
    return s


_tee_lock = threading.RLock()


class _Tee:

    PROGRESS_S = 120

    def __init__(self, stream, path):
        self.stream, self.file, self._progress_at = stream, open(path, "a", encoding="utf-8", errors="replace"), 0.0
        self._partial, self._last, self._rep, self._held = "", None, 1, None
        from pathlib import Path

        home = str(Path.home())
        for h in {home, home.replace("\\", "/")}:
            _hide.append((h, "~"))

    def write(self, s: str) -> int:
        with _tee_lock:
            return self._write(s)

    def _write(self, s: str) -> int:
        try:
            if self.stream is not None:
                self.stream.write(s)
        except (OSError, ValueError):
            pass
        n = len(s)
        if s.startswith("\r"):
            if time.time() - self._progress_at < self.PROGRESS_S:
                self._held = s[1:].rstrip()
                return n
            self._progress_at, self._held, s = time.time(), None, s[1:].rstrip() + "\n"
        elif self._held and s.strip():
            s, self._held = self._held + "\n" + s.lstrip("\n"), None
        out, lines = [], (self._partial + s).split("\n")
        self._partial = lines.pop()
        for line in lines:
            if line == self._last and line.strip():
                self._rep += 1
                continue
            if self._rep > 1:
                out.append(f"  x {self._rep}")
            self._last, self._rep = line, 1
            out.append(line)
        if out:
            try:
                self.file.write(_scrub("\n".join(out) + "\n"))
                self.file.flush()
            except (OSError, ValueError):
                pass
        return n

    def finish(self) -> None:
        tail = ([f"  x {self._rep}"] if self._rep > 1 else []) + ([self._held] if self._held else []) + \
               ([self._partial] if self._partial.strip() else [])
        self._rep, self._held, self._partial = 1, None, ""
        if tail:
            try:
                self.file.write(_scrub("\n".join(tail) + "\n"))
                self.file.flush()
            except (OSError, ValueError):
                pass

    def flush(self) -> None:
        for f in (self.stream, self.file):
            try:
                f.flush()
            except (OSError, ValueError, AttributeError):
                pass

    def fileno(self) -> int:
        return self.file.fileno()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def log_dir():
    from pathlib import Path

    if os.environ.get("KUKKIRI_LOG_DIR"):
        return Path(os.environ["KUKKIRI_LOG_DIR"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "kukkiri" / "logs"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kukkiri" / "logs"


log_file = [None]
KEEP_LOGS = 30


def start_log_file(command: str):
    from datetime import datetime

    try:
        d = log_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"kukkiri-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
        sys.stderr = _Tee(sys.stderr, path)
    except OSError:
        return None
    for old in sorted(d.glob("kukkiri-*.log"))[:-KEEP_LOGS]:
        try:
            old.unlink(missing_ok=True)
        except OSError:
            pass
    log_file[0] = path
    import atexit

    atexit.register(end_log)
    print(f"log file: {path} ({command.split()[0] if command else 'kukkiri'})", file=sys.stderr, flush=True)
    return path


def end_log() -> None:
    if isinstance(sys.stderr, _Tee) and _tee_lock.acquire(timeout=5):
        try:
            sys.stderr.finish()
        finally:
            _tee_lock.release()


def log_hint() -> str:
    return f" The full log is in {log_file[0]}: please attach it when reporting this." if log_file[0] else ""
