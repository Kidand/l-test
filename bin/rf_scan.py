"""Offline RF-DETR v2 scan for one CUDA worker. No images or previews are saved."""
from __future__ import annotations

import base64
import fcntl
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import zlib

import cv2
import numpy as np

from kukkiri.detector import CensorDetector, Detection, RFDETRSize
from kukkiri.tracker import FACE_LABEL, merge_regions
from long_scan import atomic, save, workload


def detector(meta):
    """Initialize once per process, after the scheduler sets CUDA_VISIBLE_DEVICES."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    import torch
    from kukkiri.weights import detector_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("RF-DETR worker needs a visible CUDA device")
    torch.cuda.set_device(0)
    root = Path(os.environ.get("KUKKIRI_WEIGHTS_ROOT", Path(__file__).resolve().parents[1] / "weights"))
    folder = root / "detectors" / "detector-v2"
    if not all((folder / name).is_file() for name in ("detector.json", "detector.safetensors")):
        raise FileNotFoundError("Local detector v2 missing. Run scripts/download-models.sh first.")
    # Kukkiri materializes the derived .pth using a shared temporary filename.
    with (folder / ".checkpoint.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        checkpoint = detector_checkpoint(folder)
    net = CensorDetector(checkpoint, size=RFDETRSize.SEG_MEDIUM,
                         threshold=0.2 if meta["height"] < 720 else 0.35, device="cuda")
    net.trt = False
    net.fast = True
    return net


def _layout(side, tiled):
    """Each tuple describes a view as (left, top, parent square side)."""
    views = [(0, 0, side)]
    if tiled:
        # E.g. 384px crops of a 640px square, overlapping by 128px in each axis.
        gap = 2 * side // 3
        views.extend((x, y, side + gap) for y in (0, gap) for x in (0, gap))
    return views


def _views(src, meta, side, a, b, layout):
    """Decode once. FFmpeg scales both views directly from the same source frame."""
    def scale(size):
        return f"scale={size}:{size}:flags=bilinear+accurate_rnd+full_chroma_int,format=bgr24"

    width = height = side
    filters = scale(side)
    if len(layout) > 1:
        height = layout[-1][2]
        width += height
        # Keep the original whole-frame resize exactly, even in tiled mode.
        filters = (f"split[lo][hi];[lo]{scale(side)},pad={side}:{height}[full];"
                   f"[hi]{scale(height)}[tiles];[full][tiles]hstack,format=bgr24")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-filter_threads", "2",
           "-protocol_whitelist", "file,pipe", "-ss", f"{a / meta['fps']:.9f}", "-noautorotate",
           "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", str(b - a),
           "-fps_mode", "passthrough", "-vf", filters, "-f", "rawvideo", "pipe:1"]
    size = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            for _ in range(a, b):
                buf = proc.stdout.read(size)
                if len(buf) != size:
                    raise RuntimeError("Incomplete FFmpeg scan range")
                frame = np.frombuffer(buf, np.uint8).reshape(height, width, 3)
                for index, (x, y, _) in enumerate(layout):
                    if index:
                        x += side
                    yield index, frame[y:y+side, x:x+side].copy()
            if proc.stdout.read(1) or proc.wait():
                raise RuntimeError("FFmpeg scan decoder failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def _project(det, meta, side, view):
    """Map boxes to source pixels and masks to the exact long_scan cache grid."""
    if det.label not in (0, FACE_LABEL):
        return None
    h, w = meta["height"], meta["width"]
    left, top, span = view
    x, y, r, b = (max(0, min(side, v)) for v in det.box)
    if x >= r or y >= b:
        return None
    box = ((left + x) * w // span, (top + y) * h // span,
           -(-(left + r) * w // span), -(-(top + b) * h // span))
    if det.mask is None or det.mask.ndim != 2:
        raise RuntimeError("RF-DETR segmentation mask unavailable")
    factor = (max(w, h) + 319) // 320
    rows, cols = -(-h // factor), -(-w // factor)
    cw, ch = max(1, round(cols * side / span)), max(1, round(rows * side / span))
    mx, my = (cols - cw if left else 0), (rows - ch if top else 0)
    part = cv2.resize(det.mask.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST_EXACT)
    if not part.any():
        if not det.mask.any():
            return None
        # Preserve very small non-empty masks between nearest-neighbour samples.
        part = cv2.resize(det.mask.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA) > 0
    mask = np.zeros((rows, cols), dtype=bool)
    mask[my:my+ch, mx:mx+cw] = part
    # Both RF mosaic classes use the same downstream tracking and rendering path.
    return Detection(box, float(det.score), label=0, mask=mask)


def _stitch(first, second, side, span, axis):
    """Join complementary edge fragments only when they agree across the entire seam."""
    if not first or not second:
        return first + second
    length = first[0].mask.shape[axis]
    end = round(length * side / span)
    start = length - end
    if end - start < 4:
        return first + second
    margin = max(1, (end - start) // 12)

    def strip(det):
        return det.mask.swapaxes(0, axis)[start:end]

    remaining = list(second)
    joint = []
    for left in first:
        a = strip(left)
        if a[-margin:].any():
            for i, right in enumerate(remaining):
                b = strip(right)
                shared = a & b
                if (shared[:margin].any() and shared[-margin:].any()
                        and np.count_nonzero(shared) >= 0.75 * np.count_nonzero(a | b)):
                    x, y, r, s = left.box
                    u, v, t, z = right.box
                    left = Detection((min(x,u), min(y,v), max(r,t), max(s,z)),
                                     max(left.score, right.score), 0, left.mask | right.mask)
                    remaining.pop(i)
                    break
        joint.append(left)
    return joint + remaining


def _fuse(regions, side, span):
    if len(regions) == 1:
        return merge_regions(regions[0])
    full, tl, tr, bl, br = regions
    top = _stitch(tl, tr, side, span, axis=1)
    bottom = _stitch(bl, br, side, span, axis=1)
    return merge_regions(full + _stitch(top, bottom, side, span, axis=0))


def _pack(det):
    bits = base64.b64encode(zlib.compress(np.packbits(det.mask).tobytes(), 1)).decode("ascii")
    return [list(det.box), det.score, bits]


def segment(src, meta, net, a, b, hw=False, progress=None):
    """Scan [a,b); the batch limit counts model inputs while progress counts frames."""
    if hw:
        raise ValueError("RF-DETR uses software video decoding")
    if not 0 <= a < b <= meta["frames"]:
        raise ValueError("Invalid scan range")
    batch_size = int(os.environ.get("KUKKIRI_RF_BATCH", "32"))
    if not 1 <= batch_size <= 128:
        raise ValueError("KUKKIRI_RF_BATCH must be in 1..128")
    side = int(net.model.model.resolution)
    layout = _layout(side, meta.get("rf_tiles", True))
    prev, records = None, []
    regions = [[] for _ in layout]
    views = _views(src, meta, side, a, b, layout)
    while batch := list(islice(views, batch_size)):
        before = len(records)
        outputs = net.detect_frames([frame for _, frame in batch], batch_size=batch_size)
        if len(outputs) != len(batch):
            raise RuntimeError("Missing RF-DETR inference results")
        for (index, frame), dets in zip(batch, outputs):
            if index == 0:
                tiny = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
                bins = (tiny.reshape(-1, 3).astype(np.int32) >> 5) @ np.array([64, 8, 1])
                hist = np.bincount(bins, minlength=512)
                cut = prev is not None and np.abs(hist-prev).sum() > 0.60 * len(bins)
                prev = hist
            for det in dets:
                candidate = _project(det, meta, side, layout[index])
                if candidate is not None:
                    regions[index].append(candidate)
            if index == len(layout) - 1:
                merged = _fuse(regions, side, layout[-1][2])
                records.append([bool(cut), [_pack(d) for d in merged]])
                regions = [[] for _ in layout]
        if progress is not None and len(records) != before:
            progress(len(records))
    if len(records) != b - a:
        raise RuntimeError("Incomplete RF-DETR scan")
    return records


def scan_one(source, meta, folder, a, b, net, progress=None):
    """Publish the completed receipt last so a failed segment is safe to retry."""
    records = segment(source, meta, net, a, b, progress=progress)
    row = dict(start=a, end=b, **workload(records, meta))
    stem = Path(folder) / f"{a:09d}"
    atomic(stem.with_suffix(".masks"), zlib.compress(json.dumps(records, separators=(",", ":")).encode(), 1))
    save(stem.with_suffix(".json"), row)
    return row
