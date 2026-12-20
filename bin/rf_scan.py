"""Offline RF-DETR v2 scan for one CUDA worker. No images or previews are saved."""
from __future__ import annotations

import base64
import fcntl
import json
import os
from pathlib import Path
import subprocess
import zlib

import cv2
import numpy as np

from kukkiri.detector import CensorDetector, RFDETRSize
from kukkiri.tracker import FACE_LABEL, GappedTracker, iou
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


def _batches(src, meta, side, a, b, batch_size):
    """Accurate CFR seek, CPU decode, resize to detector input before host-to-device transfer."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-filter_threads", "2",
           "-protocol_whitelist", "file,pipe", "-ss", f"{a / meta['fps']:.9f}", "-noautorotate",
           "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", str(b - a),
           "-fps_mode", "passthrough", "-vf",
           f"scale={side}:{side}:flags=bilinear+accurate_rnd+full_chroma_int,format=bgr24",
           "-f", "rawvideo", "pipe:1"]
    size = side * side * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            for first in range(a, b, batch_size):
                n = min(b - first, batch_size)
                buf = proc.stdout.read(n * size)
                if len(buf) != n * size:
                    raise RuntimeError("Incomplete FFmpeg scan range")
                yield list(np.frombuffer(buf, np.uint8).reshape(n, side, side, 3).copy())
            if proc.stdout.read(1) or proc.wait():
                raise RuntimeError("FFmpeg scan decoder failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def _clean_tracks(rows):
    """Retain ordinary mosaic tracks only. Do not interpolate across a face."""
    tracker = GappedTracker()
    output = [[cut, []] for cut, _ in rows]
    faces = [[d for d in ds if d.label == FACE_LABEL] for _, ds in rows]
    rejected = set()

    def close(tracks):
        for track in tracks:
            unsafe = track.face_frames or any(
                iou(box, face.box) > 0 for i, box in track.boxes.items() for face in faces[i]
            )
            for i in track.seen:
                box = track.raw_boxes.get(i, track.boxes[i])
                for det in rows[i][1]:
                    if det.label != 0 or not iou(det.box, box):
                        continue
                    if unsafe:
                        rejected.add(id(det))
                    elif not any(d is det for d in output[i][1]):
                        output[i][1].append(det)

    for i, (cut, ds) in enumerate(rows):
        if cut:
            close(tracker.finish())
        safe = [d for d in ds if d.label == 0 and all(not iou(d.box, f.box) for f in faces[i])]
        rows[i][1] = safe + faces[i]
        if faces[i] and not safe:
            output[i][0] = True
        close(tracker.push(i, rows[i][1]))
    close(tracker.finish())
    for row in output:
        row[1] = [d for d in row[1] if id(d) not in rejected]
    return output


def _pack(det, meta, side):
    """Convert square-input boxes and masks back to the shared long_scan format."""
    h, w = meta["height"], meta["width"]
    factor = (max(w, h) + 319) // 320
    shape = (-(-w // factor), -(-h // factor))
    x, y, r, b = det.box
    box = [max(0, x*w//side), max(0, y*h//side), min(w, -(-r*w//side)), min(h, -(-b*h//side))]
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    if det.mask is None or det.mask.ndim != 2:
        raise RuntimeError("RF-DETR segmentation mask unavailable")
    mask = cv2.resize(det.mask.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)
    if not mask.any():
        return None
    bits = base64.b64encode(zlib.compress(np.packbits(mask).tobytes(), 1)).decode("ascii")
    return [box, float(det.score), bits]


def segment(src, meta, net, a, b, hw=False, progress=None):
    """Scan [a,b) on this worker. The FFmpeg path needs neither NVDEC nor NVENC."""
    if hw:
        raise ValueError("RF-DETR uses software video decoding")
    if not 0 <= a < b <= meta["frames"]:
        raise ValueError("Invalid scan range")
    batch_size = int(os.environ.get("KUKKIRI_RF_BATCH", "32"))
    if not 1 <= batch_size <= 128:
        raise ValueError("KUKKIRI_RF_BATCH must be in 1..128")
    prev, raw = None, []
    side = int(net.model.model.resolution)
    for batch in _batches(src, meta, side, a, b, batch_size):
        outputs = net.detect_frames(batch, batch_size=batch_size)
        if len(outputs) != len(batch):
            raise RuntimeError("Missing RF-DETR inference results")
        for frame, dets in zip(batch, outputs):
            tiny = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            bins = (tiny.reshape(-1, 3).astype(np.int32) >> 5) @ np.array([64, 8, 1])
            hist = np.bincount(bins, minlength=512)
            cut = prev is not None and np.abs(hist - prev).sum() > 0.60 * len(bins)
            prev = hist
            raw.append([bool(cut), [d for d in dets if d.label in (0, FACE_LABEL)]])
        if progress is not None:
            progress(len(raw))
    return [[cut, [item for det in ds if (item := _pack(det, meta, side)) is not None]]
            for cut, ds in _clean_tracks(raw)]


def scan_one(source, meta, folder, a, b, net, progress=None):
    """Publish the completed receipt last so a failed segment is safe to retry."""
    records = segment(source, meta, net, a, b, progress=progress)
    row = dict(start=a, end=b, **workload(records, meta))
    stem = Path(folder) / f"{a:09d}"
    atomic(stem.with_suffix(".masks"), zlib.compress(json.dumps(records, separators=(",", ":")).encode(), 1))
    save(stem.with_suffix(".json"), row)
    return row
