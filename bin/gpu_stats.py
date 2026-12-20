"""Coordinator-side device sampling and per-worker elapsed times.

Utilization, power and memory are device-wide nvidia-smi samples, including
idle periods and other clients. Task times are wall seconds supplied by the
worker. Concurrent task times can overlap and are not CUDA kernel timings.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time


def _number(value, upper=math.inf):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) and 0 <= n <= upper else None


def _query():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,power.draw",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, timeout=3, text=True, errors="replace",
        env={**os.environ, "LC_ALL": "C"},
    )
    rows = {}
    for fields in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(fields) != 5:
            continue
        index, uuid, util, memory, power = (field.strip() for field in fields)
        if index.isdecimal() and uuid.startswith("GPU-"):
            rows[index] = (uuid.lower(), _number(util, 100), _number(memory), _number(power))
    if not rows:
        raise ValueError("no GPU rows")
    return rows


class _Metric:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.peak = self.current = None

    def add(self, value):
        self.current = value
        if value is not None:
            self.count += 1
            self.total += value
            self.peak = max(value, self.peak if self.peak is not None else value)

    def mean(self):
        return round(self.total / self.count, 2) if self.count else None


def _timings():
    return dict(tasks=0, task_seconds=0.0, windows=0, frames=0, batches=0,
                segments=0, max_batch_size=0, max_task_seconds=0.0)


def _snapshot(totals):
    seconds = totals["task_seconds"]
    return dict(totals, task_seconds=round(seconds, 4),
                max_task_seconds=round(totals["max_task_seconds"], 4),
                frames_per_task_second=round(totals["frames"]/seconds, 3) if seconds else None,
                mean_batch_size=round(totals["windows"]/totals["batches"], 3)
                if totals["batches"] else None)


class GpuStats:
    """One daemon per phase. No subprocess or file I/O on the task completion path."""

    def __init__(self, ids, path, phase, interval=1.0, report=True):
        self.ids = [str(g).strip() for g in ids]
        self.path = Path(path)
        self.phase = phase
        self.interval = max(0.1, float(interval))
        self.report = report
        self._start = time.monotonic()
        self._end = None
        self._state = "running"
        self._lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-stats", daemon=True)
        self._indices = {}
        self._bindings = {}
        self._metrics = {}
        self._tasks = {g: _timings() for g in self.ids}
        self._kinds = {g: {} for g in self.ids}
        self._failures = 0
        self._error = None
        self._save_error = None

    def __enter__(self):
        self._start = time.monotonic()
        try:
            self._thread.start()
        except RuntimeError as exc:
            # If the host cannot start a sampling thread, still retain final task counts.
            self._failures += 1
            self._error = type(exc).__name__
        return self

    def bind(self, gpu, uuid):
        """Map a CUDA ordinal to a physical UUID reported after worker startup."""
        value = str(uuid).strip().lower()
        if value and value != "none":
            with self._lock:
                self._bindings[str(gpu)] = value if value.startswith(("gpu-", "mig-")) else "gpu-"+value

    def record(self, gpu, *, seconds, windows=0, frames=0, batches=0, segments=0,
               batch_size=0, kind="task", uuid=None):
        gpu = str(gpu)
        if uuid is not None:
            self.bind(gpu, uuid)
        if gpu not in self._tasks:
            return
        with self._lock:
            by_kind = self._kinds[gpu].setdefault(kind, _timings())
            for row in (self._tasks[gpu], by_kind):
                row["tasks"] += 1
                row["task_seconds"] += seconds
                row["windows"] += windows
                row["frames"] += frames
                row["batches"] += batches
                row["segments"] += segments
                row["max_batch_size"] = max(row["max_batch_size"], batch_size)
                row["max_task_seconds"] = max(row["max_task_seconds"], seconds)

    def _sample(self):
        rows = _query()
        with self._lock:
            self._error = None
            for index, (uuid, *values) in rows.items():
                self._indices[index] = uuid
                if uuid not in self._metrics:
                    self._metrics[uuid] = [_Metric() for _ in values]
                for metric, value in zip(self._metrics[uuid], values):
                    metric.add(value)

    def _card(self, gpu):
        name = self._bindings.get(gpu, self._indices.get(gpu, gpu.lower()))
        matches = [k for k in self._metrics if k.startswith(name)]
        # An unresolvable MIG device or ambiguous prefix must not report another GPU's stats.
        key = matches[0] if len(matches) == 1 else None
        util, memory, power = self._metrics.get(key, (_Metric(), _Metric(), _Metric()))
        return dict(**_snapshot(self._tasks[gpu]),
                    by_kind={kind: _snapshot(row) for kind, row in self._kinds[gpu].items()},
                    samples=util.count, util_avg_pct=util.mean(), util_peak_pct=util.peak,
                    memory_peak_mib=memory.peak, power_avg_w=power.mean(), power_peak_w=power.peak,
                    util_pct=util.current if not self._error else None,
                    memory_mib=memory.current if not self._error else None,
                    power_w=power.current if not self._error else None)

    def summary(self):
        with self._lock:
            return dict(phase=self.phase, state=self._state,
                        elapsed_s=round((self._end or time.monotonic())-self._start, 3),
                        interval_s=self.interval, sampling_errors=self._failures,
                        sampling_error=self._error, cards={g:self._card(g) for g in self.ids})

    def _save(self, final=False):
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as f:
                tmp = Path(f.name)
                json.dump(self.summary(), f, indent=2, allow_nan=False)
                f.write("\n")
            # A slow sampler must not replace the final snapshot with a stale report.
            with self._publish_lock:
                if final or not self._stop.is_set():
                    tmp.replace(self.path)
                    tmp = None
            self._save_error = None
        except (OSError, TypeError, ValueError) as exc:
            self._save_error = type(exc).__name__
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _run(self):
        available = True
        while not self._stop.is_set():
            start = time.monotonic()
            if available:
                try:
                    self._sample()
                except (OSError, subprocess.SubprocessError, ValueError, csv.Error) as exc:
                    with self._lock:
                        self._failures += 1
                        self._error = type(exc).__name__
                    if isinstance(exc, FileNotFoundError):
                        available = False
            if self._stop.is_set():
                return
            self._save()
            self._stop.wait(max(0.05, self.interval-(time.monotonic()-start)))

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        with self._lock:
            self._end = time.monotonic()
            self._state = "complete" if exc_type is None else "interrupted"
        if self._thread.is_alive():
            self._thread.join(timeout=0.1)
        self._save(final=True)
        if self._save_error:
            print(f"GPU stats could not be saved ({self._save_error}).", file=sys.stderr)
        if self.report:
            data = self.summary()
            print(f"GPU stats [{self.phase}] elapsed={data['elapsed_s']:.1f}s", file=sys.stderr)
            for gpu, row in data["cards"].items():
                def metric(k, unit):
                    return "N/A" if row[k] is None else f"{row[k]:.1f}{unit}"
                print(f"GPU {gpu}  avg={metric('util_avg_pct', '%')}  "
                      f"peak_mem={metric('memory_peak_mib', 'MiB')}  power={metric('power_avg_w', 'W')}  "
                      f"task={row['task_seconds']:.2f}s  "
                      f"LTX={row['by_kind'].get('ltx',{}).get('task_seconds',0):.2f}s  "
                      f"segments={row['segments']}  "
                      f"windows={row['windows']}  batches={row['batches']}  "
                      f"frames={row['frames']}", file=sys.stderr)


def table(snapshot):
    """Format only telemetry, never filenames or detection coordinates."""
    def number(x):
        return "-" if x is None else f"{x:.1f}"
    lines = [f"{snapshot['phase']}  {snapshot['state']}  {snapshot['elapsed_s']:.1f}s",
             "GPU        Util%    Avg%   Peak%  MiB-peak   Watts  Work(s)   LTX(s)   s/win  Wins  Batches  Avg-B"]
    for gpu, row in snapshot["cards"].items():
        ltx = row["by_kind"].get("ltx", {})
        seconds = ltx.get("task_seconds", 0)
        per_window = seconds / ltx["windows"] if ltx.get("windows") else None
        lines.append(
            f"{gpu:<9} {number(row['util_pct']):>6} {number(row['util_avg_pct']):>7} "
            f"{number(row['util_peak_pct']):>7} {number(row['memory_peak_mib']):>9} "
            f"{number(row['power_w']):>7} {row['task_seconds']:>8.1f} {seconds:>8.1f} "
            f"{number(per_window):>7} {row['windows']:>5} {row['batches']:>8} "
            f"{number(row['mean_batch_size']):>6}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Display a job's per-device statistics.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    try:
        while True:
            data = None
            if args.file.is_file():
                data = json.loads(args.file.read_text())
            elif not args.watch:
                parser.error("Statistics not found. Start the corresponding phase first.")
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(table(data) if data else "Waiting for GPU statistics...", flush=True)
            if not args.watch or (data and data["state"] != "running"):
                break
            time.sleep(1)
    except KeyboardInterrupt:
        pass
