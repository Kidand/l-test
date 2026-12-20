"""Prepare CPU LTX inputs, retaining adjacent FFmpeg decodes under a memory cap."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import subprocess
import threading
from typing import TYPE_CHECKING

import numpy as np

from kukkiri.geometry import LEAD, SEAM, keep_lead, lead_canvas
from kukkiri.video_io import TO_BGR, frame_rate_mode

if TYPE_CHECKING:
    from window_plan import Window


SIZE = 512
# At most 72 MiB per cached decoder for the BGR seam (covers a 1080p frame).
MAX_SEAM_BYTES = 72 << 20


def _area(rect):
    x, y, r, b = rect
    return (r-x)*(b-y)


def chain_rects(windows):
    """Crop once for consecutive windows; cap extra pipe traffic for moving tracks.

    Map only windows with a reusable successor. The decoder is retired as soon
    as the final window in a group consumes its prefix.
    """
    groups, rects = {}, {}
    for w in windows:
        rect = w.rect
        chain, bounds, smallest = groups.pop(w.previous, ([], rect, _area(rect)))
        x0, y0, x1, y1 = bounds
        a, b, c, d = rect
        merged = min(x0,a), min(y0,b), max(x1,c), max(y1,d)
        smallest = min(smallest, _area(rect))
        if _area(merged) > 1.5*smallest or _area(merged)*3*SEAM > MAX_SEAM_BYTES:
            rects.update(dict.fromkeys(chain[:-1], bounds))
            chain, merged, smallest = [], rect, _area(rect)
        chain.append(w.key)
        groups[w.key] = chain, merged, smallest
    for chain, bounds, _ in groups.values():
        rects.update(dict.fromkeys(chain[:-1], bounds))
    return rects


def _prior(previous: Window, path: Path, origin: tuple[int, int]):
    # The overlap needs the previous crop's original scale and padding. Shift
    # both rectangles by the same vector so intersections remain exact, even
    # when the old crop extends beyond the newly decoded rectangle.
    x0, y0 = origin
    a, b, c, d = previous.rect
    layout = replace(previous, rect=(a-x0, b-y0, c-x0, d-y0)).layout(SIZE)
    last = np.load(path, mmap_mode="r", allow_pickle=False)
    if last.shape != (previous.length, SIZE, SIZE, 3) or last.dtype != np.uint8:
        raise ValueError("Invalid previous LTX canvas")
    return keep_lead(layout, last)


class _Decoder:
    def __init__(self, src, meta, start, stop, rect):
        x, y, x1, y1 = self.rect = rect
        self.stop = stop
        self.tail = None
        convert = TO_BGR.replace("bt601", "bt709") if meta.get("matrix") == "bt709" else TO_BGR
        # Preserve the native chroma conversion, including odd crop origins.
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-filter_threads", "1"]
        if start:
            cmd.extend(["-ss", f"{start/meta['fps']:.9f}"])
        cmd.extend(["-noautorotate", "-i", str(src), "-map", "0:v:0", "-an", "-sn",
                    "-frames:v", str(stop-start), *frame_rate_mode("ffmpeg", "passthrough"),
                    "-vf", f"{convert},crop={x1-x}:{y1-y}:{x}:{y}:exact=1", "-pix_fmt", "bgr24",
                    "-threads:v", "1", "-f", "rawvideo", "pipe:1"])
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        # Larger pipes avoid waking Python for every few rows of a large BGR crop.
        try:
            import fcntl
            fcntl.fcntl(self.proc.stdout, fcntl.F_SETPIPE_SZ, 1 << 20)
        except (ImportError, AttributeError, OSError):
            pass  # Unsupported platform or the container limits pipe capacity.

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.stdout.close()
        self.proc.wait()

    def chunks(self, window, keep):
        x0, y0, r, b = self.rect
        x, y, x1, y1 = window.rect
        w, h = r-x0, b-y0
        step = min(8, max(1, (32 << 20) // (w*h*3)))
        prefix = self.tail
        tail_start = window.length-SEAM if keep else window.length
        self.tail = np.empty((SEAM,h,w,3), np.uint8) if keep else None
        pos = 0
        while pos < window.length:
            n = LEAD if pos == 0 and window.previous is not None else min(step, window.length-pos)
            if prefix is not None and pos < SEAM:
                raw = prefix[pos:min(SEAM, pos+n)]
            else:
                prefix = None
                if pos >= tail_start:
                    raw = self.tail[pos-tail_start:pos-tail_start+n]
                else:
                    raw = np.empty((min(n, tail_start-pos),h,w,3), np.uint8)
                view = memoryview(raw).cast("B")
                while view:
                    got = self.proc.stdout.readinto(view)
                    if not got:
                        raise RuntimeError("Short FFmpeg read while preparing LTX window")
                    view = view[got:]
            yield pos, raw[:, y-y0:y1-y0, x-x0:x1-x0]
            pos += len(raw)


class DecoderPool:
    """Bounded per-GPU LRU. A miss or a chain moving GPUs uses a normal accurate seek."""
    def __init__(self, src, meta, capacity=2):
        if capacity < 1:
            raise ValueError("Decoder capacity must be positive")
        self.src, self.meta = src, meta
        self._idle = OrderedDict()
        self._capacity = capacity
        self._slots = threading.BoundedSemaphore(capacity)
        self._lock = threading.Lock()
        self._busy = self.hits = self.misses = 0
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
            while self._idle:
                self._idle.popitem()[1].close()

    @contextmanager
    def reader(self, segment, window, decode_rect):
        start = segment + window.start
        stop = start + window.length
        rect = decode_rect or window.rect
        x, y, x1, y1 = window.rect
        a, b, c, d = rect
        if not (0 <= a <= x < x1 <= c <= self.meta["width"] and 0 <= b <= y < y1 <= d <= self.meta["height"]):
            raise ValueError("Decode rectangle must contain the requested crop")
        keep = (decode_rect is not None and window.length >= 2*SEAM and stop < self.meta["frames"]
                and _area(rect)*3*SEAM <= MAX_SEAM_BYTES)
        with self._slots:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Decoder pool is closed")
                reader = self._idle.pop((segment, window.previous, start), None)
                if reader is None:
                    self.misses += 1
                    if self._busy + len(self._idle) == self._capacity:
                        self._idle.popitem(last=False)[1].close()
                else:
                    self.hits += 1
                self._busy += 1
            retain = False
            try:
                if reader is None:
                    end = self.meta["frames"] if keep else stop
                    reader = _Decoder(self.src, self.meta, start, end, rect)
                else:
                    a, b, c, d = reader.rect
                    if not (a <= x < x1 <= c and b <= y < y1 <= d and (not keep or reader.rect == rect)):
                        raise ValueError("Stale decoder geometry")
                yield reader.chunks(window, keep)
                if stop == reader.stop:
                    if reader.proc.stdout.read(1) or reader.proc.wait():
                        raise RuntimeError("FFmpeg window decode failed")
                retain = keep
            finally:
                with self._lock:
                    self._busy -= 1
                    if retain and not self._closed:
                        key = segment, window.key, stop-SEAM
                        if key in self._idle:
                            self._idle.pop(key).close()
                        self._idle[key] = reader
                    elif reader is not None:
                        reader.close()


def prepare_window(src: Path, meta: dict, segment_start: int, window: Window,
                   previous: Window | None, prior_path: Path | None, *,
                   decoder_pool: DecoderPool | None = None, decode_rect=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Produce THWC uint8 BGR and the reprojected lead for a segment-local window."""
    import torch

    x, y, x1, y1 = window.rect
    if not (0 <= x < x1 <= meta["width"] and 0 <= y < y1 <= meta["height"]):
        raise ValueError("Window rectangle outside the source")
    start = segment_start + window.start
    if segment_start < 0 or window.start < 0 or window.length <= 0 or start + window.length > meta["frames"]:
        raise ValueError("Invalid absolute window frame range")
    prior = None
    if window.previous is not None:
        if (previous is None or prior_path is None or window.previous != previous.key
                or window.track_id != previous.track_id or previous.end - SEAM + 1 != window.start
                or previous.length < SEAM or window.length < LEAD):
            raise ValueError("Missing or mismatched LTX predecessor")
        prior = _prior(previous, prior_path, (x, y))
    elif previous is not None or prior_path is not None:
        raise ValueError("Unexpected LTX predecessor")
    if decoder_pool is not None and (decoder_pool.src != src or decoder_pool.meta != meta):
        raise ValueError("Window belongs to a different decoder pool")

    w, h = x1-x, y1-y
    output = np.empty((window.length, SIZE, SIZE, 3), dtype=np.uint8)
    lead = None
    pool = decoder_pool or DecoderPool(src, meta)
    with torch.inference_mode(), pool.reader(segment_start, window, decode_rect if decoder_pool else None) as chunks:
        for pos, raw in chunks:
            n = len(raw)
            chunk = replace(window, start=window.start+pos, end=window.start+pos+n-1, rect=(0, 0, w, h))
            frames = dict(zip(chunk.frames, torch.from_numpy(raw)))
            canvas = chunk.canvas(frames, SIZE)
            output[pos:pos+n] = canvas.crops.numpy()
            if pos == 0 and prior is not None:
                prefix = lead_canvas(prior, canvas, frames, SIZE)
                if prefix is None:
                    raise RuntimeError("Missing LTX overlap frames")
                lead = prefix.numpy()
            del canvas, frames, raw
    return output, lead
