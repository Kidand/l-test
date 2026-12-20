"""Synthetic B-frame, odd crop, multi-track and continuation parity tests."""
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
from segment_inputs import load_prepared, prepare_segment, segment_bytes
from window_inputs import prepare_window
from window_plan import Window


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class SegmentInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.src = Path(tmp.name)/"test.mp4"
        cls.meta = dict(width=640, height=360, fps=30, frames=150, matrix="bt709")
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "testsrc2=size=640x360:rate=30:duration=5", "-c:v", "libx264",
                        "-g", "48", "-bf", "3", "-pix_fmt", "yuv420p", str(cls.src)], check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.offset = 11
        self.first = Window(1, 4, 99, (5, 19, 260, 342))
        self.child = Window(1, 88, 105, (113, 7, 600, 204), self.first.key)
        self.result = self.src.with_suffix(".npy")

    def load(self, w, prev=None):
        task = SimpleNamespace(window=w, previous=prev, input_dir=self.directory,
                               path=lambda p: self.result)
        return load_prepared(task)

    def prior(self):
        # Generate only the required overlap from a deterministic synthetic input.
        prior = np.lib.format.open_memmap(self.result, mode="w+", dtype=np.uint8,
                                         shape=(self.first.length, 512, 512, 3))
        k = np.arange(9)[:,None,None,None]
        prior[84:93] = (k*11 + np.arange(512)[None,:,None,None]) % 256
        prior.flush()

    def test_one_decode_many_windows(self):
        # Multiple simultaneous regions, a gap, an odd origin, tiny and
        # frame-aligned final windows, and a successor submitted out of order.
        windows = [self.child, Window(7, 108, 109, (415, 1, 637, 350)), self.first,
                   Window(3, 7, 22, (11, 7, 614, 290)), Window(5, 138, 138, (26, 20, 259, 137))]
        with patch("window_inputs.subprocess.Popen", wraps=subprocess.Popen) as ff:
            stats = prepare_segment(self.src, self.meta, self.offset, windows, self.directory)
        self.assertEqual(ff.call_count, 1)
        self.assertEqual(stats["windows"], len(windows))
        self.assertEqual(stats["window_frames"], sum(w.length for w in windows))
        self.assertEqual(stats["decoded_frames"], 138-4+1)
        self.assertEqual(stats["cache_bytes"], segment_bytes(windows))
        stored = sum(f.stat().st_size for f in self.directory.iterdir())
        self.assertLessEqual(stored, stats["cache_bytes"])
        self.assertLess(stats["cache_bytes"]-stored, 4096*len(windows))
        self.prior()
        for w in windows:
            prev = self.first if w.previous is not None else None
            crops, lead = self.load(w, prev)
            expected, expected_lead = prepare_window(self.src, self.meta, self.offset, w, prev,
                                                      self.result if prev else None)
            self.assertTrue(crops.flags.c_contiguous and crops.flags.writeable)
            np.testing.assert_array_equal(crops, expected)
            np.testing.assert_array_equal(lead, expected_lead)

    def test_cached_predecessor_and_bt601(self):
        meta = dict(self.meta, matrix="unknown")
        child = replace(self.child, rect=(53, 7, 599, 342))
        self.prior()
        stats = prepare_segment(self.src, meta, self.offset, [child], self.directory)
        self.assertEqual(stats["decoded_frames"], child.length)
        crops, lead = self.load(child, self.first)
        expected, expected_lead = prepare_window(self.src, meta, self.offset, child, self.first, self.result)
        np.testing.assert_array_equal(crops, expected)
        np.testing.assert_array_equal(lead, expected_lead)
        # A writable tensor view never alters the prepared data on disk.
        crops[0] ^= 255
        np.testing.assert_array_equal(self.load(child, self.first)[0], expected)

    def test_empty_or_invalid_plan(self):
        w = self.child
        def prepare(windows):
            return prepare_segment(self.src, self.meta, self.offset, windows, self.directory)
        self.assertEqual(prepare([])["decoded_frames"], 0)
        for invalid in ([w,w], [replace(w, end=150)], [replace(w, start=97,end=98)],
                        [replace(w, rect=(0, 0, 641, 360))]):
            with self.assertRaises(ValueError):
                prepare(invalid)
        self.assertFalse(list(self.directory.iterdir()))
        prepare([w])
        with self.assertRaises(ValueError):
            self.load(w)
        with self.assertRaises(ValueError):
            self.load(w, replace(self.first, track_id=7))
        with self.assertRaises(FileExistsError):
            prepare([w])
        next(self.directory.iterdir()).write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.load(w, self.first)

    def test_truncated_source_is_rejected(self):
        tail = Window(1, 133, 150, (1, 5, 257, 163))
        with self.assertRaisesRegex(RuntimeError, "Short FFmpeg read"):
            prepare_segment(self.src, dict(self.meta, frames=200), self.offset, [tail], self.directory)


if __name__ == "__main__":
    unittest.main()
