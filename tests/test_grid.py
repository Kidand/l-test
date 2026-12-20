"""CPU-only coverage for the pixel-grid detector and the Kukkiri adapter."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from kukkiri.block_grid import detect_blocks
from kukkiri.grid_detector import GridDetector
from kukkiri.tracker import GappedTracker, is_face_track


def background():
    y, x = np.indices((384, 640))
    return np.stack((x // 4, y // 2, (x + y) // 5), axis=2).astype(np.uint8)


def mosaic(frame, x, y, pitch, w=12, h=10):
    block_values = np.random.default_rng(x + y).integers(5, 250, (h, w, 3), dtype=np.uint8)
    x2, y2 = x + pitch * w, y + pitch * h
    frame[y:y2, x:x2] = cv2.resize(block_values, (x2-x, y2-y), interpolation=cv2.INTER_NEAREST)
    return x, y, x2, y2


class GridTests(unittest.TestCase):
    def test_no_grid(self):
        vertical = background()
        vertical[:, ::8] = 255
        for img in (background(), vertical, vertical.transpose(1, 0, 2), np.zeros((8, 8, 3), np.uint8)):
            self.assertEqual(detect_blocks(img), [])

    def test_multiple_pitches_and_non_aligned_origins(self):
        frame = background()
        boxes = {mosaic(frame, 17, 19, 11), mosaic(frame, 285, 80, 23)}
        dets = GridDetector().detect_frames([frame])[0]
        self.assertEqual({d.box for d in dets}, boxes)
        for d in dets:
            self.assertEqual(d.label, 0)
            self.assertEqual(d.mask.dtype, np.bool_)

    def test_tracking_and_log(self):
        frames, boxes = [], []
        for i in range(6):
            frame = background()
            boxes.append(mosaic(frame, 35 + i*6, 53 + i, 14))
            frames.append(frame)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.jsonl"
            detector = GridDetector(log_path=path)
            outputs = detector.detect_frames(frames[:2]) + detector.detect_frames(frames[2:])
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            self.assertEqual([r["frame"] for r in rows], list(range(len(frames))))
            self.assertEqual([r["boxes"] for r in rows], [[list(b)] for b in boxes])
            self.assertTrue(all(r["pitch"] == [14] for r in rows))
        tracker = GappedTracker()
        for i, detections in enumerate(outputs):
            self.assertFalse(tracker.push(i, detections))
        tracks = tracker.finish()
        self.assertEqual(len(tracks), 1)
        self.assertFalse(is_face_track(tracks[0]))
        self.assertEqual(tracks[0].seen, list(range(len(frames))))

    def test_invalid_and_threshold(self):
        with self.assertRaises(ValueError):
            detect_blocks(np.zeros((128, 256), np.uint8))
        frame = background()
        mosaic(frame, 31, 80, 13)
        self.assertEqual(GridDetector(1.0).detect_frames([frame]), [[]])


if __name__ == "__main__":
    unittest.main()
