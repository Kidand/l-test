"""Plan segment-local LTX work using Kukkiri's own cached-detection pathway.

No decoded frames, CUDA contexts or model weights are needed to plan a segment.
Only Window descriptors leave the planning process. The compositor runs the
same tracking logic over the same records, so it retains the masks and fades.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from typing import Mapping

import numpy as np

from kukkiri.geometry import ClipCanvas, SEAM, _canvas_gpu, _fit, clip_window
from kukkiri.remaster import RemasterConfig, _detect_loop
from kukkiri.streaming import JobSource, SpanEmitter, routes_to_ltx
from kukkiri.tracker import GappedTracker


WindowKey = tuple[int, int]


@dataclass(frozen=True)
class Window:
    """Inclusive, zero-based frame indices within a single segment."""

    track_id: int
    start: int
    end: int
    rect: tuple[int, int, int, int]
    previous: WindowKey | None = None

    @property
    def key(self) -> WindowKey:
        return self.track_id, self.start

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def frames(self) -> list[int]:
        return list(range(self.start, self.end + 1))

    def _scale(self, size):
        x0, y0, x1, y1 = self.rect
        return size / max(x1 - x0, y1 - y0)

    def layout(self, size: int = 512) -> ClipCanvas:
        """Rebuild the crop metadata used by keep_lead without retaining pixels."""
        scale = self._scale(size)
        shape, pad = _fit(self.rect, scale, size)
        return ClipCanvas(self.frames, [self.rect] * self.length, (scale, scale),
                          [shape] * self.length, [pad] * self.length, None)

    def canvas(self, frames, size: int = 512) -> ClipCanvas:
        """Use the original resize, padding and rounding on a segment-indexed frame store."""
        return _canvas_gpu(self.frames, frames, size, [self.rect] * self.length, self._scale(size))


def plan_source(records) -> JobSource:
    """Return a closed, populated JobSource for the supplied cached records."""
    cfg = RemasterConfig()
    n = len(records)
    source = JobSource(n)
    if n:
        # With detector.replay set, _detect_loop consumes only the batch length
        # and cut/detection records. No image-dependent checks are enabled.
        batches = SimpleQueue()
        batches.put([None] * n)
        batches.put(None)
        stats = {"n_detections": 0, "n_tracks": 0, "tracks": []}
        tracker = GappedTracker(max_gap=cfg.gap, min_length=cfg.min_length)
        _detect_loop(SimpleNamespace(replay=records), batches, tracker,
                     SpanEmitter(min_length=cfg.min_length), source, stats, cfg.cut_tv)
        if stats["n_frames"] != n:
            raise ValueError("Window planning did not consume all scan records")
    source.close(n)
    return source


def build_plan(records, frame_hw, min_side: float) -> list[tuple]:
    """Emit native jobs in their original order, including BasicVSR++ jobs."""
    source = plan_source(records)
    jobs = []
    while (job := source.q.get_nowait()) is not None:
        _, track, span, _ = job
        if routes_to_ltx(track, span, min_side, frame_hw[0]):
            track.ltx_frames.update(span)
        jobs.append(job)
    return jobs


def ltx_windows(jobs, frame_hw, min_side: float) -> list[Window]:
    """Retain only LTX windows; a BasicVSR++ window breaks a lead chain."""
    windows, leads = [], {}
    for _, track, span, weights in jobs:
        key = track.track_id, span[0]
        previous = leads.pop(key, None)
        if not routes_to_ltx(track, span, min_side, frame_hw[0]):
            continue
        rect = clip_window(track, span, frame_hw)
        windows.append(Window(track.track_id, span[0], span[-1], rect, previous))
        if weights.get(span[-1], 1.0) < 1.0:
            leads[(track.track_id, span[-1] - SEAM + 1)] = key
    return windows


class ReplayLtx:
    """Feed completed BGR canvases back through the native blending pipeline."""

    canvas = 512
    needs_pixels = False

    def __init__(self, results: Mapping[WindowKey, Path]):
        self.results = results

    def warm(self, n_frames: int) -> None:
        pass

    def restore_clip(self, tr, sp, cc) -> np.ndarray:
        key = tr.track_id, sp[0]
        if key not in self.results:
            raise RuntimeError(f"Missing LTX result for window {key}")
        # Copy-on-write mappings are writable from torch.from_numpy without
        # mutating stored results. The segment owner removes them after commit.
        clip = np.load(self.results[key], mmap_mode="c", allow_pickle=False)
        if clip.shape != (len(sp), self.canvas, self.canvas, 3) or clip.dtype != np.uint8:
            raise ValueError(f"Invalid LTX result for window {key}")
        return clip
