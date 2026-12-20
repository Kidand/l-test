"""Synthetic geometry only. Track identity, duplicate rejection, and mask motion."""
from itertools import permutations
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
from kukkiri.detector import Detection
from kukkiri.tracker import GappedTracker, Track, merge_regions
from window_plan import build_plan, ltx_windows


HW = (64, 128)


def region(x, w=24, y=10, h=20, *, score=0.9, scale=1):
    mask = np.zeros(HW, dtype=bool)
    mask[y:y+h, x:x+w] = True
    box = tuple(v * scale for v in (x, y, x+w, y+h))
    return Detection(box, score, 0, mask)


class MultiTrackerTests(unittest.TestCase):
    def test_touching_masks_generate_independent_windows(self):
        records = [(False, [region(10), region(33)]) for _ in range(8)]
        jobs = build_plan(records, HW, 0)
        self.assertEqual(len(ltx_windows(jobs, HW, 0)), 2)
        self.assertEqual({tr.track_id for _, tr, _, _ in jobs}, {0, 1})
        for _, tr, span, _ in jobs:
            self.assertEqual(len(span), 8)
            for i in span:
                self.assertEqual(tr.masks[i].sum(), 24 * 20)

    def test_overlapping_duplicates_merge_and_retain_full_mask(self):
        a, b, partial = region(10), region(13), region(14, 6)
        for dets in permutations([a, b, partial]):
            merged, = merge_regions(list(dets))
            self.assertEqual(merged.box, (10, 10, 37, 30))
            np.testing.assert_array_equal(merged.mask, a.mask | b.mask)

    def test_cross_region_candidate_does_not_fuse_neighbors(self):
        left, right = region(10), region(33)
        for score in (0.55, 0.9, 0.99):
            spanning = region(10, 47, score=score)
            for dets in permutations([left, right, spanning]):
                found = merge_regions(list(dets))
                self.assertCountEqual([r.box for r in found], [left.box, right.box])

    def test_pairwise_deduplication_does_not_chain(self):
        # Adjacent IoUs exceed 0.5, the two end masks represent different areas.
        a, b, c = region(10), region(17), region(24)
        for dets in permutations([a, b, c]):
            found = merge_regions(list(dets))
            self.assertEqual(len(found), 2)
            np.testing.assert_array_equal(found[0].mask | found[1].mask, a.mask | b.mask | c.mask)

    def test_partial_tiles_cannot_delete_full_frame_mask_pixels(self):
        full = region(10, 100)
        tiles = [region(10, 36), region(74, 36)]
        for dets in permutations([full, *tiles]):
            merged = merge_regions(list(dets))
            np.testing.assert_array_equal(np.logical_or.reduce([d.mask for d in merged]), full.mask)

    def test_order_change_with_equal_boxes_preserves_identity(self):
        a, b = region(10), region(40)
        a.box = b.box = (10, 10, 64, 30)
        tracker = GappedTracker()
        tracker.push(0, [a, b])
        tracker.push(1, [b, a])
        tracks = tracker.finish()
        self.assertEqual(len(tracks), 2)
        for track in tracks:
            np.testing.assert_array_equal(track.masks[0], track.masks[1])

    def test_gap_interpolates_scaled_masks_and_boxes_together(self):
        for scale in (1, 6):
            a, b = region(10, scale=scale), region(16, w=27, y=13, scale=scale)
            tracker = GappedTracker()
            tracker.push(0, [a])
            tracker.push(1, [])
            tracker.push(2, [])
            tracker.push(3, [b])
            track, = tracker.finish()
            self.assertEqual(track.seen, [0, 3])
            for i in range(4):
                expected = region(10 + 2*i, w=24+i, y=10+i, scale=scale)
                self.assertEqual(track.boxes[i], expected.box)
                np.testing.assert_array_equal(track.masks[i], expected.mask)

    def test_gap_preserves_silhouette_and_never_wraps(self):
        a, b = region(0), region(6)
        a.mask[14:18, 4:8] = False
        b.mask[14:18, 10:14] = False
        track = Track(0)
        track.add(0, a)
        track.add(2, b)
        expected = region(3).mask
        expected[14:18, 7:11] = False
        np.testing.assert_array_equal(track.masks[1], expected)
        self.assertIs(track.masks[0], a.mask)
        self.assertIs(track.masks[2], b.mask)

    def test_unmasked_detections_keep_box_fallback(self):
        a, b = region(0), region(1)
        a.mask = b.mask = None
        merged, = merge_regions([a, b])
        self.assertEqual(merged.box, (0, 10, 25, 30))
        self.assertIsNone(merged.mask)


if __name__ == "__main__":
    unittest.main()
