"""Decode and prepare one scheduler task without creating a GPU context."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING

import numpy as np

from kukkiri.geometry import LEAD, SEAM, keep_lead, lead_canvas
from kukkiri.video_io import TO_BGR, frame_rate_mode

if TYPE_CHECKING:
    from window_plan import Window


SIZE = 512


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


def prepare_window(src: Path, meta: dict, segment_start: int, window: Window,
                   previous: Window | None, prior_path: Path | None) -> tuple[np.ndarray, np.ndarray | None]:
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

    w, h = x1-x, y1-y
    convert = TO_BGR.replace("bt601", "bt709") if meta.get("matrix") == "bt709" else TO_BGR
    # Convert the entire YUV image first, exactly as FfmpegFrameStore does.
    # Cropping before chroma upsampling changes odd offsets and edge pixels.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-filter_threads", "1"]
    if start:
        cmd.extend(["-ss", f"{start/meta['fps']:.9f}"])
    cmd.extend(["-noautorotate", "-i", str(src), "-map", "0:v:0", "-an", "-sn",
                "-frames:v", str(window.length), *frame_rate_mode("ffmpeg", "passthrough"),
                "-vf", f"{convert},crop={w}:{h}:{x}:{y}:exact=1", "-pix_fmt", "bgr24",
                "-threads:v", "1", "-f", "rawvideo", "pipe:1"])
    output = np.empty((window.length, SIZE, SIZE, 3), dtype=np.uint8)
    lead = None
    # Keep only a small chunk of source pixels, even for full-width 4K crops.
    step = min(8, max(1, (32 << 20) // (w*h*3)))
    with torch.inference_mode(), subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                                   bufsize=0) as proc:
        try:
            pos = 0
            while pos < window.length:
                n = LEAD if pos == 0 and prior is not None else min(step, window.length-pos)
                raw = np.empty((n, h, w, 3), dtype=np.uint8)
                view = memoryview(raw).cast("B")
                while view:
                    got = proc.stdout.readinto(view)
                    if not got:
                        raise RuntimeError("Short FFmpeg read while preparing LTX window")
                    view = view[got:]
                chunk = replace(window, start=window.start+pos, end=window.start+pos+n-1,
                                rect=(0, 0, w, h))
                frames = dict(zip(chunk.frames, torch.from_numpy(raw)))
                canvas = chunk.canvas(frames, SIZE)
                output[pos:pos+n] = canvas.crops.numpy()
                if pos == 0 and prior is not None:
                    prefix = lead_canvas(prior, canvas, frames, SIZE)
                    if prefix is None:
                        raise RuntimeError("Missing LTX overlap frames")
                    lead = prefix.numpy()
                pos += n
                del canvas, frames, raw
            if proc.stdout.read(1) or proc.wait():
                raise RuntimeError("FFmpeg window decode failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    return output, lead
