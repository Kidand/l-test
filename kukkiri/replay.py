"""Bounded CPU composition of precomputed LTX windows in presentation order."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from time import perf_counter

import torch

from kukkiri.geometry import fixed_canvas_layout
from kukkiri.streaming import _accumulate_job_gpu, _blend_frame_gpu


class _FrameStats(list):
    """Pass only scalars back to the ordered writer, never full alpha planes."""

    def record(self, track_id, fi, alpha=None):
        self.append((track_id, fi, None if alpha is None else alpha.amax()))


@torch.inference_mode()
def _compose(fi, tracks, parts, frame, hw):
    start = perf_counter()
    stats = _FrameStats()
    touched = _blend_frame_gpu(fi, tracks, parts, frame, hw, region_stats=stats)
    return touched, stats, perf_counter()-start


def replay_cpu(source, frames, ltx, sink, region_stats, timings):
    """Process a *closed*, all-LTX job source. Preserve track and seam order.

    The decoder supplies a single writable base frame per job. Independent
    frames may finish in any order, but only the writer updates the counters
    and sends pixels to FFmpeg. The queue bounds both decoded frames and
    pending work if the encoder is slower than composition.
    """
    started = perf_counter()
    workers = int(os.environ.get("LTEST_REPLAY_THREADS", "2"))
    if not 1 <= workers <= 8:
        raise ValueError("LTEST_REPLAY_THREADS must be in 1..8")
    starts = {}
    while (job := source.q.get_nowait()) is not None:
        _, tr, sp, weights = job
        tr.ltx_frames.update(sp)
        starts.setdefault(sp[0], []).append((tr, sp, weights))

    count = 0
    blend_seconds = writer_seconds = read_seconds = open_seconds = 0.
    acc = {}
    pending = deque()
    touched = set()

    def write(fi, frame, result):
        nonlocal writer_seconds, blend_seconds
        if result is not None:
            changed, maxima, seconds = result.result()
            blend_seconds += seconds
            for entry in maxima:
                region_stats.record(*entry)
            if changed:
                touched.add(fi)
        t = perf_counter()
        sink(fi, frame)
        writer_seconds += perf_counter() - t

    def submit(fi, frame):
        nonlocal open_seconds
        if fi in starts:
            t = perf_counter()
            for tr, sp, weights in starts.pop(fi):
                layout = fixed_canvas_layout(tr, sp, frames.hw, ltx.canvas)
                clip = torch.from_numpy(ltx.restore_clip(tr, sp, layout))
                # The cached canvases are read-only in composition. Views
                # pin the mapping only until its last frame has been used.
                _accumulate_job_gpu(tr, sp, weights, layout, clip, 1, acc, copy=False)
            open_seconds += perf_counter()-t
        tracks = source.by_frame.pop(fi, ())
        if not tracks:
            return None
        tracks.sort(key=lambda tr: (fi in tr.fade, tr.start, tr.track_id))
        parts = {}
        for tr in tracks:
            key = (tr.track_id, fi)
            if key in acc:
                parts[key] = acc.pop(key)
        return pool.submit(_compose, fi, tracks, parts, frame, frames.hw)

    with ThreadPoolExecutor(workers, thread_name_prefix="blend") as pool, \
            ThreadPoolExecutor(1, thread_name_prefix="encode") as writer:
        decoder = frames.iter_ordered()
        try:
            while True:
                if len(pending) >= 2*workers + 2:
                    pending.popleft().result()
                t = perf_counter()
                frame = next(decoder, None)
                read_seconds += perf_counter()-t
                if frame is None:
                    break
                result = submit(count, frame)
                pending.append(writer.submit(write, count, frame, result))
                count += 1
            for future in pending:
                future.result()
        finally:
            decoder.close()
            for future in pending:
                future.cancel()
    if count != len(frames) or starts or source.by_frame or acc:
        raise RuntimeError("Replay did not consume the complete segment")
    timings.update(replay_threads=workers, decode_read_s=read_seconds, window_open_s=open_seconds,
                   blend_worker_s=blend_seconds, writer_block_s=writer_seconds,
                   pipeline_s=perf_counter()-started)
    return touched
