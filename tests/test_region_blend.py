"""Verify per-track compositing counts on synthetic tensor and numpy frames."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kukkiri.streaming import JobSource, RegionStats, _blend_frame_gpu, restore_stream
from kukkiri.tracker import Track


class RegionBlendTests(unittest.TestCase):
    def test_final_alpha_and_missing_crop(self):
        # The second track has a mask but fades fully behind the first.
        tracks = [Track(0), Track(1, fade={2: 0.0}), Track(2)]
        for use_tensor in (False, True):
            frame = np.zeros((8, 8, 3), np.uint8)
            if use_tensor:
                frame = torch.from_numpy(frame)
            acc = {(i, 2): [(1.0, torch.full((8, 8, 3), 10+i, dtype=torch.uint8),
                              (0, 0), (8, 8), (0, 0, 8, 8), None, None, 1)] for i in (0, 1)}
            stats = RegionStats()
            self.assertTrue(_blend_frame_gpu(2, tracks, acc, frame, (8, 8), region_stats=stats))
            self.assertEqual(int(frame[0, 0, 0]), 10)
            result = stats.summary()
            self.assertEqual([result[k] for k in ("planned", "blended", "empty_alpha", "missing")], [3, 1, 1, 1])
            self.assertEqual(result["tracks"][1]["empty_alpha_ranges"], [[2, 3]])
            self.assertEqual(result["tracks"][2]["missing_ranges"], [[2, 3]])

    def test_seams_and_multitrack_replay(self):
        source = JobSource(4)
        frames = np.zeros((4, 16, 32, 3), np.uint8)
        for key, x in [(4, 1), (7, 24)]:
            track = Track(key)
            for i in range(4):
                track.boxes[i] = (x, 3, x+6, 12)
                mask = np.zeros((16, 32), bool)
                mask[3:12, x:x+6] = key == 4 or i == 3
                track.masks[i] = mask
            source.put((2, track, [0, 1, 2], {0: 1.0 if key == 4 else 0, 1: 1.0, 2: 0.5}))
            source.put((3, track, [2, 3], {2: 0.5, 3: 1.0}))
        source.close(4)
        ltx = SimpleNamespace(canvas=16, needs_pixels=False,
                              restore_clip=lambda tr, sp, cc: np.full((len(sp), 16, 16, 3), 20, np.uint8))
        restorer = SimpleNamespace(device="cpu", ltx_min_size=0, ltx=ltx)
        stats = RegionStats()
        stats._BLOCK = 2
        with patch.dict(os.environ, KUKKIRI_DEVICE="cpu", KUKKIRI_MATCH_MEAN="0"), \
                patch.object(torch.cuda, "is_available", return_value=False):
            touched = restore_stream(source, frames, restorer, lambda *_: None, region_stats=stats)
        self.assertEqual(touched, set(range(4)))
        result = json.loads(json.dumps(stats.summary()))
        self.assertEqual([result[k] for k in ("planned", "blended", "empty_alpha", "missing")], [8, 5, 2, 1])
        self.assertEqual(result["tracks"][0]["blended"], 4)
        self.assertEqual(result["tracks"][1], dict(track_id=7, start=0, end=4, planned=4, blended=1,
                                                   missing=1, empty_alpha=2, missing_ranges=[[0, 1]],
                                                   empty_alpha_ranges=[[1, 3]]))

    def test_empty_segment(self):
        self.assertEqual(RegionStats().summary(), dict(planned=0, blended=0, empty_alpha=0, missing=0, tracks=[]))


if __name__ == "__main__":
    unittest.main()
