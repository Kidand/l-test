"""Decode a segment once and fan its frames out to the requested LTX windows.

The caller owns a private, short-lived directory and waits for prepare_segment
before dispatching any of its windows. These files are never resume receipts.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from kukkiri.geometry import LEAD, SEAM, lead_canvas
from window_inputs import DecoderPool, SIZE, _prior


_FRAME_BYTES = SIZE * SIZE * 3


def _size(window):
    x, y, r, b = window.rect
    raw = LEAD * (r-x) * (b-y) * 3 if window.previous is not None else 0
    return window.length * _FRAME_BYTES + raw


def segment_bytes(windows) -> int:
    """Budget a page-rounded file per input, including any raw overlap prefix."""
    return sum(((_size(w) + 4095) // 4096) * 4096 for w in windows)


def _path(directory: Path, window):
    return directory / f"{window.track_id}-{window.start}.bgr"


def _span(meta, start, windows):
    """Single enclosing decode. FFmpeg converts the full YUV frame before cropping."""
    left, top = meta["width"], meta["height"]
    right = bottom = 0
    keys = set()
    for w in windows:
        x, y, r, b = w.rect
        if not (0 <= x < r <= meta["width"] and 0 <= y < b <= meta["height"]):
            raise ValueError("Window rectangle outside the source")
        if not (start >= 0 and 0 <= w.start <= w.end and start + w.end < meta["frames"]):
            raise ValueError("Window outside the source timeline")
        if w.previous is not None and w.length < LEAD:
            raise ValueError("Window too short for its overlap reference")
        if w.key in keys:
            raise ValueError("Duplicate input window")
        keys.add(w.key)
        left, top = min(left, x), min(top, y)
        right, bottom = max(right, r), max(bottom, b)
    return replace(windows[0], end=max(w.end for w in windows), previous=None,
                   rect=(left, top, right, bottom))


def prepare_segment(src, meta, start, windows, directory) -> dict:
    """Prepare even dependent windows before inference; reproject the lead on demand."""
    import torch

    begin = time.monotonic()
    windows = sorted(windows, key=lambda w: w.start)
    stats = dict(windows=len(windows), window_frames=sum(w.length for w in windows),
                 decoded_frames=0, cache_bytes=segment_bytes(windows), seconds=0.0)
    if not windows:
        return stats
    span = _span(meta, start, windows)
    x0, y0 = span.rect[:2]
    active = {}
    cursor = 0
    try:
        with torch.inference_mode(), DecoderPool(src, meta, capacity=1) as pool, \
                pool.reader(start, span, None) as chunks:
            for pos, raw in chunks:
                first = span.start + pos
                stop = first + len(raw)
                stats["decoded_frames"] += len(raw)
                # Maintain one file per currently visible window. Already
                # completed windows occupy no working RAM or file handles.
                while cursor < len(windows) and windows[cursor].start < stop:
                    w = windows[cursor]
                    active[w] = _path(directory, w).open("xb")
                    cursor += 1
                if not active:
                    continue
                frames = dict(enumerate(torch.from_numpy(raw), first))
                for w, f in list(active.items()):
                    a, z = max(first, w.start), min(stop, w.end+1)
                    x, y, r, b = w.rect
                    rect = x-x0, y-y0, r-x0, b-y0
                    chunk = replace(w, start=a, end=z-1, rect=rect)
                    crops = chunk.canvas(frames, SIZE).crops.numpy()
                    f.write(memoryview(crops).cast("B"))
                    del crops
                    if w.previous is not None and a < w.start + LEAD:
                        # The predecessor's restored pixels are not available
                        # yet. Retain only the original region needed to project
                        # its overlap, with no lossy resize round-trip.
                        saved = f.tell()
                        offset = (a-w.start) * (b-y) * (r-x) * 3
                        f.seek(w.length * _FRAME_BYTES + offset)
                        end = min(z, w.start + LEAD)
                        prefix = raw[a-first:end-first, y-y0:b-y0, x-x0:r-x0]
                        f.write(memoryview(np.ascontiguousarray(prefix)).cast("B"))
                        f.seek(saved)
                    if z == w.end+1:
                        f.close()
                        del active[w]
        if cursor != len(windows) or active or stats["decoded_frames"] != span.length:
            raise RuntimeError("Incomplete segment preparation")
    finally:
        for f in active.values():
            f.close()
    stats["seconds"] = round(time.monotonic()-begin, 5)
    return stats


def load_prepared(task):
    """Map one cached uint8 canvas and derive its exact nine-frame lead, if any."""
    import torch

    window = task.window
    previous = task.previous
    path = _path(task.input_dir, window)
    if path.stat().st_size != _size(window):
        raise ValueError("Incomplete prepared window")
    # A private mapping gives torch a writable view without mutating the cache.
    buf = np.memmap(path, dtype=np.uint8, mode="c")
    split = window.length * _FRAME_BYTES
    crops = buf[:split].reshape(window.length, SIZE, SIZE, 3)
    if window.previous is None:
        if previous is not None:
            raise ValueError("Unexpected LTX predecessor")
        return crops, None
    if (previous is None or previous.key != window.previous or previous.track_id != window.track_id
            or previous.end-SEAM+1 != window.start or previous.length < SEAM or window.length < LEAD):
        raise ValueError("Missing or mismatched LTX predecessor")
    x, y, r, b = window.rect
    prefix = buf[split:].reshape(LEAD, b-y, r-x, 3)
    with torch.inference_mode():
        prior = _prior(previous, task.path(previous), (x,y))
        layout = replace(window, end=window.start+LEAD-1, rect=(0,0,r-x,b-y)).layout(SIZE)
        frames = dict(zip(layout.frames, torch.from_numpy(prefix), strict=True))
        lead = lead_canvas(prior, layout, frames, SIZE)
        if lead is None:
            raise RuntimeError("Missing LTX overlap frames")
        return crops, lead.numpy()
