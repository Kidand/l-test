"""Pixel-grid backend for ordinary 2D object footage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from kukkiri.block_grid import detect_blocks
from kukkiri.detector import Detection


class GridDetector:
    """Detect on original BGR pixels and pass masks to Kukkiri's normal tracker."""

    trt = False
    cpu_only = True

    def __init__(self, threshold: float = 0.0, log_path: str | None = None):
        self.threshold = threshold
        self.log_path = Path(log_path) if log_path else None
        self.frame_index = 0
        self._previous = {}

    def _frame(self, frame):
        if not isinstance(frame, np.ndarray):
            frame = frame.detach().cpu().numpy()
        h, w = frame.shape[:2]
        found, pitches, current = [], [], {}
        for mask, score, pitch in detect_blocks(frame):
            if score < self.threshold:
                continue
            x, y, bw, bh = cv2.boundingRect(mask.view(np.uint8))
            box = x, y, x + bw, y + bh
            # Keep static masks shared. For large frames, compact only the tracker
            # mask (never the input to the detector) as in the RF-DETR path.
            scale = max(1, (max(w, h) + 319) // 320)
            if scale > 1:
                shape = (-(-w // scale), -(-h // scale))
                mask = cv2.resize(mask.astype(np.float32), shape, interpolation=cv2.INTER_AREA) >= 0.5
            previous = self._previous.get(box)
            if previous is not None and np.array_equal(previous, mask):
                mask = previous
            current[box] = mask
            found.append(Detection(box, float(score), label=0, mask=mask))
            pitches.append(int(pitch))
        self._previous = current
        row = dict(frame=self.frame_index, boxes=[d.box for d in found], pitch=pitches,
                   scores=[round(d.score, 4) for d in found], width=w, height=h)
        self.frame_index += 1
        return found, row

    def detect_frames(self, frames, batch_size=32):
        first = self.frame_index
        results = [self._frame(f) for f in frames]
        if self.log_path and results:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("x" if not first else "a", encoding="utf-8") as log:
                for _, row in results:
                    print(json.dumps(row, separators=(",", ":")), file=log)
        return [dets for dets, _ in results]


def main():
    parser = argparse.ArgumentParser(description="Scan a video for pixel grids without loading any ML models.")
    parser.add_argument("input")
    parser.add_argument("-o", "--output", required=True, help="New JSONL file, one record per frame")
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()
    detector = GridDetector(args.threshold, args.output)
    cap = cv2.VideoCapture(args.input)
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += bool(detector.detect_frames([frame])[0])
    finally:
        cap.release()
    if not detector.frame_index:
        parser.error("No video frames decoded")
    print(f"Grid detected on {count}/{detector.frame_index} frames")


if __name__ == "__main__":
    main()
