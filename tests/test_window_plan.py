"""Synthetic cached detections and result arrays. No media, models or CUDA needed."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
from kukkiri.detector import Detection
from kukkiri.geometry import CLIP, SEAM, fixed_canvas_layout
from kukkiri.tracker import FACE_LABEL
from window_plan import ReplayLtx, build_plan, ltx_windows, plan_source


HW = (100, 160)


def det(x=15, width=40, label=0, score=0.93):
    mask = np.zeros(HW, dtype=bool)
    mask[5:20, x:x+width] = True
    return Detection((x, 5, x+width, 20), score, label, mask)


class PlanTests(unittest.TestCase):
    def test_unusable_records(self):
        for records in ([], [(False, [])], [(False, [det(score=0.2)])],
                        [(False, [det(label=1)])] * 101):
            self.assertEqual(build_plan(records, HW, 0), [])

    def test_replay_keeps_both_mosaic_classes_across_seam(self):
        records = [(False, [det(label=FACE_LABEL), det(100, label=FACE_LABEL if i == 55 else 0)])
                   for i in range(101)]
        windows = ltx_windows(build_plan(records, HW, 0), HW, 0)
        self.assertEqual({w.key for w in windows}, {(0, 0), (1, 0), (0, 84), (1, 84)})

    def test_exact_seam_weights_and_native_layout(self):
        records = [(False, [det(15 + i // 12)]) for i in range(193)]
        jobs = build_plan(records, HW, 0)
        windows = ltx_windows(jobs, HW, 0)
        self.assertEqual([w.start for w in windows], [0, 84, 168])
        self.assertEqual([w.length for w in windows], [96, 96, 25])
        self.assertEqual([w.previous for w in windows], [None, (0, 0), (0, 84)])
        self.assertNotEqual(windows[0].rect, windows[-1].rect)
        sums = np.zeros(len(records))
        for window, (end, track, span, weights) in zip(windows, jobs):
            self.assertEqual(end, window.end)
            self.assertEqual(span, window.frames)
            self.assertEqual(window.layout(), fixed_canvas_layout(track, span, HW, 512))
            for i in span:
                sums[i] += weights[i]
        np.testing.assert_allclose(sums, np.ones(len(records)), atol=1e-12)
        source = plan_source(records)
        self.assertEqual(source.n_jobs, 3)
        self.assertEqual(source.frontier, len(records))
        self.assertEqual(source.pending[0], 1)
        self.assertEqual(source.pending[CLIP-SEAM], 2)

    def test_gap_interpolation_and_cut(self):
        records = [(False, [det(15)]), (False, []), (False, [det(19)]), (True, [det(21)])]
        jobs = build_plan(records, HW, 0)
        windows = ltx_windows(jobs, HW, 0)
        self.assertEqual([w.frames for w in windows], [[0, 1, 2], [3]])
        self.assertEqual(jobs[0][1].boxes[1], det(17).box)
        self.assertNotEqual(windows[0].track_id, windows[1].track_id)
        self.assertIsNone(windows[1].previous)

    def test_basic_window_interrupts_lead_chain(self):
        records = [(False, [det(width=30 if 84 <= i < 180 else 40)]) for i in range(193)]
        jobs = build_plan(records, HW, 0.35)
        windows = ltx_windows(jobs, HW, 0.35)
        self.assertEqual(len(jobs), 3)
        self.assertEqual([w.key for w in windows], [(0, 0), (0, 168)])
        self.assertIsNone(windows[1].previous)
        self.assertNotIn(100, jobs[0][1].ltx_frames)

    def test_two_independent_chains(self):
        records = [(False, [det(), det(100)]) for _ in range(120)]
        windows = ltx_windows(build_plan(records, HW, 0), HW, 0)
        self.assertEqual({w.key: w.previous for w in windows},
                         {(0, 0): None, (1, 0): None, (0, 84): (0, 0), (1, 84): (1, 0)})

    def test_split_and_merge_keep_native_fades(self):
        together = (False, [det()])
        apart = (False, [det(15, 20), det(35, 20)])
        splits = build_plan([together] * 3 + [apart] * 4, HW, 0)
        child = next(tr for _, tr, _, _ in splits if tr.start == 3)
        self.assertEqual([child.fade[i] for i in range(3, 7)], [0.2, 0.4, 0.6, 0.8])
        merged = build_plan([apart] * 3 + [together] * 8, HW, 0)
        absorbed = next(tr for _, tr, _, _ in merged if tr.end == 2)
        self.assertEqual([absorbed.fade[i] for i in range(3)], [0.75, 0.5, 0.25])
        remaining = next(tr for _, tr, _, _ in merged if tr.end == 10)
        np.testing.assert_array_equal(remaining.masks[1], det().mask)

    def test_replay_is_lossless_and_fails_on_invalid_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.npy"
            clip = np.random.default_rng(1).integers(0, 256, (1, 512, 512, 3), dtype=np.uint8)
            np.save(path, clip)
            tr = SimpleNamespace(track_id=4)
            replay = ReplayLtx({(4, 84): path})
            self.assertFalse(replay.needs_pixels)
            replay.warm(96)
            result = replay.restore_clip(tr, [84], None)
            np.testing.assert_array_equal(result, clip)
            result[:] = 0
            np.testing.assert_array_equal(np.load(path), clip)
            with self.assertRaises(RuntimeError):
                replay.restore_clip(tr, [0], None)
            with self.assertRaises(ValueError):
                replay.restore_clip(tr, [84, 85], None)
            np.save(path, clip.astype(np.float16))
            with self.assertRaises(ValueError):
                replay.restore_clip(tr, [84], None)


if __name__ == "__main__":
    unittest.main()
