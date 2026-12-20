"""Synthetic RF output and FFmpeg input, no model files or GPU required."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
import rf_scan as rf
from kukkiri.detector import Detection
from kukkiri.tracker import FACE_LABEL
from long_scan import read_masks, unpack

SIDE = 60
META = dict(width=200, height=100, min_side=0, fps=10, frames=10, detector="rf")


def rect(x, y, r, b, label=0):
    mask = np.zeros((SIDE, SIDE), bool)
    mask[y:b, x:r] = True
    return Detection((x, y, r, b), .9, label, mask)


class Detector:
    model = SimpleNamespace(model=SimpleNamespace(resolution=SIDE))

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.sizes = []

    def detect_frames(self, views, batch_size):
        self.sizes.append(len(views))
        return [next(self.outputs) for _ in views]


def views(src, meta, side, a, b, layout):
    for frame in range(a, b):
        for index in range(len(layout)):
            # Alternating tile values must not trigger scene cuts.
            intensity = (frame >= 3) * 255 if not index else index * 50
            yield index, np.full((side, side, 3), intensity, np.uint8)


class RfTileTests(unittest.TestCase):
    def test_cache_replay_does_not_merge_distinct_groups_again(self):
        meta = dict(META, width=320, height=180)
        def candidate(x):
            mask = np.zeros((180,320), bool)
            mask[20:55,x:x+70] = True
            return Detection((x,20,x+70,55), .9, 0, mask)
        fused = rf._fuse([[candidate(100)], [candidate(115)], [candidate(128)], [], []], 384, 640)
        self.assertEqual(len(fused), 2)
        plan = rf.workload([[False, [rf._pack(d) for d in fused]]] * 3, meta)
        self.assertEqual((plan["windows"], plan["ltx_regions"], plan["multi_region_frames"]), (2, 6, 3))

    @patch.dict(os.environ, KUKKIRI_RF_BATCH="3")
    @patch.object(rf, "_views", views)
    def test_full_and_tile_duplicates_plus_small_target(self):
        # A shared central mask in five views. Only one tile sees the second mask.
        outputs = [[rect(24, 24, 36, 36)], [rect(40, 40, 60, 60)], [rect(0, 40, 20, 60)],
                   [rect(40, 0, 60, 20)], [rect(0, 0, 20, 20), rect(45, 45, 50, 50)]]
        net = Detector(outputs * 6)
        progress = []
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = rf.scan_one(None, META, folder, 0, 6, net, progress=progress.append)
            decoded = read_masks(folder, row, META)
        self.assertEqual(net.sizes, [3] * 10)
        self.assertEqual(progress, list(range(1, 7)))
        self.assertEqual([cut for cut, _ in decoded], [False] * 3 + [True, False, False])
        self.assertEqual(row["windows"], 4)
        self.assertEqual(row["ltx"], 6)
        self.assertEqual(row["ltx_regions"], 12)
        for _, ds in decoded:
            self.assertEqual([d.box for d in ds], [(80, 40, 120, 60), (170, 85, 180, 90)])
            for d in ds:
                x, y, r, b = d.box
                self.assertTrue(d.mask[y:b, x:r].all())
                self.assertEqual(d.mask.sum(), (r - x) * (b - y))

    @patch.object(rf, "_views", views)
    def test_no_class_veto_or_track_loss(self):
        plain = rect(5, 5, 12, 12)
        other = rect(5, 5, 12, 12, FACE_LABEL)
        unrelated = rect(30, 30, 54, 54, label=1)
        net = Detector([[plain], [other, unrelated], [plain, other]])
        meta = dict(META, rf_tiles=False)
        rows = rf.segment(None, meta, net, 0, 3)
        self.assertEqual([len(ds) for _, ds in rows], [1, 1, 1])
        self.assertFalse(any(cut for cut, _ in rows))
        self.assertEqual(rf.workload(rows, meta)["ltx"], 3)

    @patch.object(rf, "_views", views)
    def test_stitch_crossing_edges_and_keep_light_overlap(self):
        net = Detector([[], [rect(10, 10, 60, 60)], [rect(0, 10, 50, 60)],
                        [rect(10, 0, 60, 50)], [rect(0, 0, 50, 50)],
                        [], [rect(8, 6, 51, 24)], [rect(10, 6, 50, 24)], [], []])
        rows = rf.segment(None, META, net, 0, 2)
        self.assertEqual([d.box for d in unpack(rows[0][1], META)], [(20, 10, 180, 90)])
        self.assertEqual(len(rows[1][1]), 2)

    def test_non_square_mask_and_tiny_target(self):
        meta = dict(META, width=1920, height=1080)
        m = np.zeros((384, 384), bool)
        m[-1, -1] = True
        d = Detection((383, 383, 401, 401), .9, FACE_LABEL, m)
        mapped = rf._project(d, meta, 384, (256, 256, 640))
        self.assertEqual(mapped.label, 0)
        self.assertEqual(mapped.mask.shape, (180, 320))
        self.assertTrue(mapped.mask[-1, -1])
        self.assertEqual(mapped.box[2:], (1920, 1080))
        m.fill(False)
        self.assertIsNone(rf._project(d, meta, 384, (0, 0, 384)))

    def test_ffmpeg_whole_frame_and_crop_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "synthetic.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=200x100:rate=10:duration=1", "-c:v", "ffv1", str(src)],
                           check=True)
            def decode(side, tiled):
                return [v for _, v in rf._views(src, META, side, 2, 7, rf._layout(side, tiled))]
            full, large, combined = decode(60, False), decode(100, False), decode(60, True)
        self.assertEqual(len(combined), 25)
        for i in range(5):
            expected = [full[i]] + [large[i][y:y+60, x:x+60] for y in (0, 40) for x in (0, 40)]
            for actual, reference in zip(combined[i*5:(i+1)*5], expected):
                np.testing.assert_array_equal(actual, reference)


if __name__ == "__main__":
    unittest.main()
