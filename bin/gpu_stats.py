"""Coordinator-side device sampling and per-worker elapsed times.

Utilization, power and memory are device-wide nvidia-smi samples, including
idle periods and other clients. Task times are wall seconds supplied by the
worker. Concurrent task times can overlap and are not CUDA kernel timings.
Active-period statistics span the first through last completed LTX call,
including gaps between calls. Tail time includes encoding and worker shutdown.
"""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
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


class _UtilHistory:
    """Query a UUID's samples even if its first batch is reported much later.

    Compact prefix sums cost 16 bytes per valid sample. A live snapshot can
    trim both model warmup and the encoding tail without rescanning the log.
    """

    def __init__(self):
        self.times = array("d")
        self.totals = array("d", [0.0])

    def add(self, timestamp, value):
        if value is not None:
            self.times.append(timestamp)
            self.totals.append(self.totals[-1] + value)

    def between(self, first, last):
        lo = bisect_left(self.times, first)
        hi = bisect_right(self.times, last)
        if lo == hi:
            return 0, None
        return hi-lo, round((self.totals[hi]-self.totals[lo]) / (hi-lo), 2)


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
        self._history = {}
        self._ltx_span = {}
        self._pipeline = {}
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

    def profile(self, gpu, counters):
        """Workers report cumulative transfer and CUDA event counters, not deltas."""
        with self._lock:
            self._pipeline[str(gpu)] = dict(counters)

    def record(self, gpu, *, seconds, windows=0, frames=0, batches=0, segments=0,
               batch_size=0, kind="task", uuid=None, started_at=None):
        """Use worker monotonic time for LTX, excluding queue and result-write delays."""
        gpu = str(gpu)
        if uuid is not None:
            self.bind(gpu, uuid)
        if gpu not in self._tasks:
            return
        with self._lock:
            if kind == "ltx" and seconds > 0:
                # Older callers omit the timestamp. Estimate only in that case.
                start = started_at if started_at is not None else time.monotonic() - seconds
                end = start + seconds
                first, last = self._ltx_span.get(gpu, (start, end))
                self._ltx_span[gpu] = max(self._start, min(start, first)), max(end, last)
            by_kind = self._kinds[gpu].setdefault(kind, _timings())
            # Blocked time is not work. Preserve it in the detailed breakdown.
            waiting = kind in ("prepare_wait", "queue_wait")
            for row in ((by_kind,) if waiting else (self._tasks[gpu], by_kind)):
                row["tasks"] += 1
                row["task_seconds"] += seconds
                row["windows"] += windows
                row["frames"] += frames
                row["batches"] += batches
                row["segments"] += segments
                row["max_batch_size"] = max(row["max_batch_size"], batch_size)
                row["max_task_seconds"] = max(row["max_task_seconds"], seconds)

    def _sample(self):
        started = time.monotonic()
        rows = _query()
        sampled = (started + time.monotonic()) / 2
        with self._lock:
            if self._end is not None:
                return
            self._error = None
            for index, (uuid, *values) in rows.items():
                self._indices[index] = uuid
                if uuid not in self._metrics:
                    self._metrics[uuid] = [_Metric() for _ in values]
                    self._history[uuid] = _UtilHistory()
                self._history[uuid].add(sampled, values[0])
                for metric, value in zip(self._metrics[uuid], values):
                    metric.add(value)

    def _card(self, gpu, now):
        name = self._bindings.get(gpu, self._indices.get(gpu, gpu.lower()))
        matches = [k for k in self._metrics if k.startswith(name)]
        # An unresolvable MIG device or ambiguous prefix must not report another GPU's stats.
        key = matches[0] if len(matches) == 1 else None
        util, memory, power = self._metrics.get(key, (_Metric(), _Metric(), _Metric()))
        kinds = self._kinds[gpu]
        count, average = 0, None
        first_s = last_s = active_s = duty = tail = None
        if gpu in self._ltx_span:
            first, last = self._ltx_span[gpu]
            first_s, last_s = round(first-self._start, 4), round(last-self._start, 4)
            active = last-first
            active_s = round(active, 4)
            tail = round(max(0, now-last), 4)
            if active > 0:
                duty = min(100.0, round(100*kinds["ltx"]["task_seconds"]/active, 2))
                if key is not None:
                    count, average = self._history[key].between(first, last)
        return dict(**_snapshot(self._tasks[gpu]),
                    pipeline=self._pipeline.get(gpu, {}).copy(),
                    by_kind={kind: _snapshot(row) for kind, row in kinds.items()},
                    first_ltx_s=first_s, last_ltx_s=last_s, active_s=active_s, tail_s=tail,
                    active_samples=count, active_util_avg_pct=average, ltx_duty_pct=duty,
                    prepare_wait_s=round(kinds.get("prepare_wait", {}).get("task_seconds", 0), 4),
                    queue_wait_s=round(kinds.get("queue_wait", {}).get("task_seconds", 0), 4),
                    samples=util.count, util_avg_pct=util.mean(), util_peak_pct=util.peak,
                    memory_peak_mib=memory.peak, power_avg_w=power.mean(), power_peak_w=power.peak,
                    util_pct=util.current if not self._error else None,
                    memory_mib=memory.current if not self._error else None,
                    power_w=power.current if not self._error else None)

    def summary(self):
        with self._lock:
            now = self._end if self._end is not None else time.monotonic()
            return dict(phase=self.phase, state=self._state,
                        elapsed_s=round(now-self._start, 3),
                        interval_s=self.interval, sampling_errors=self._failures,
                        sampling_error=self._error, cards={g:self._card(g,now) for g in self.ids})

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
                timing = ""
                if row["active_s"] is not None:
                    timing = (f"  active={metric('active_s', 's')}  active_avg={metric('active_util_avg_pct', '%')}"
                              f"  LTX_duty={metric('ltx_duty_pct', '%')}  prepare_wait={row['prepare_wait_s']:.2f}s"
                              f"  queue_wait={row['queue_wait_s']:.2f}s  tail={metric('tail_s', 's')}")
                print(f"GPU {gpu}  avg={metric('util_avg_pct', '%')}  "
                      f"peak_mem={metric('memory_peak_mib', 'MiB')}  power={metric('power_avg_w', 'W')}  "
                      f"task={row['task_seconds']:.2f}s  "
                      f"LTX={row['by_kind'].get('ltx',{}).get('task_seconds',0):.2f}s  "
                      f"segments={row['segments']}  "
                      f"windows={row['windows']}  batches={row['batches']}  "
                      f"frames={row['frames']}{timing}", file=sys.stderr)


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
    if any(row.get("active_s") is not None for row in snapshot["cards"].values()):
        tail = "Since(s)" if snapshot["state"] == "running" else "Tail(s)"
        lines.extend(["", "GPU       Start(s)  Active(s)  Active%  Samples   LTX%  PrepWait(s)  QueueWait(s)  " + tail])
        for gpu, row in snapshot["cards"].items():
            lines.append(
                f"{gpu:<9} {number(row.get('first_ltx_s')):>8} {number(row.get('active_s')):>10} "
                f"{number(row.get('active_util_avg_pct')):>8} {row.get('active_samples', 0):>8} "
                f"{number(row.get('ltx_duty_pct')):>6} {number(row.get('prepare_wait_s')):>12} "
                f"{number(row.get('queue_wait_s')):>13} {number(row.get('tail_s')):>8}")
    if any(row.get("pipeline") for row in snapshot["cards"].values()):
        lines.extend(["", "GPU      H2D GiB  Stage(s)  Fallbacks  VAE-in(s)    DiT(s)  VAE-out(s)  D2H(s)"])
        for gpu, row in snapshot["cards"].items():
            p = row.get("pipeline", {})
            lines.append(
                f"{gpu:<8} {p.get('h2d_bytes',0)/(1<<30):>7.2f} {number(p.get('h2d_enqueue_s')):>9} "
                f"{p.get('h2d_fallbacks',0):>10} {number(p.get('vae_encode_s')):>10} "
                f"{number(p.get('dit_s')):>9} {number(p.get('vae_decode_s')):>11} {number(p.get('d2h_s')):>7}")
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
