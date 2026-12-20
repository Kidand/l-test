"""CPU replay parity on synthetic frames, without network, weights or GPUs."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kukkiri.geometry import clip_spans, clip_weights
from kukkiri.replay import replay_cpu
from kukkiri.streaming import JobSource, RegionStats, restore_stream
from kukkiri.tracker import Track
from kukkiri.video_io_sw import encoder_args


class Frames:
    device = "cpu"

    def __init__(self):
        self.hw = (192, 256)
        self.frames = torch.randint(256, (25, *self.hw, 3), dtype=torch.uint8,
                                    generator=torch.Generator().manual_seed(1))
        self.closed = False

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        return self.frames[i]

    def iter_ordered(self):
        try:
            yield from self.frames
        finally:
            self.closed = True


class CachedLtx:
    canvas = 96
    needs_pixels = False

    def restore_clip(self, tr, sp, layout):
        return np.random.default_rng(123 * tr.track_id + sp[0]).integers(
            0, 256, size=(len(sp), self.canvas, self.canvas, 3), dtype=np.uint8)


def closed_source(frames):
    src = JobSource(len(frames))
    for tid, start, end, width in [(0, 2, 22, 115), (1, 8, 16, 40)]:
        tr = Track(tid)
        for fi in range(start, end + 1):
            x = 12+fi*3+tid*80
            tr.boxes[fi] = (x, 30, x+width, 103)
            mask = np.zeros(frames.hw, bool)
            mask[30:103, x:x+width] = True
            tr.masks[fi] = mask
            if tid:
                tr.fade[fi] = 0.5
        spans = clip_spans(start, end, clip=10, seam=3)
        for sp, weights in zip(spans, clip_weights(spans, seam=3)):
            src.put((sp[-1], tr, sp, weights))
    src.close(len(frames))
    return src


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, KUKKIRI_DEVICE="cpu", LTEST_REPLAY_THREADS="2"))
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_order_seams_fades_and_empty_frames(self):
        serial, parallel = Frames(), Frames()
        before, after = RegionStats(), RegionStats()
        timing, order = {}, []
        model = SimpleNamespace(device="cpu", ltx=CachedLtx(), ltx_min_size=0)
        touched = restore_stream(closed_source(serial), serial, model, lambda *_: None, region_stats=before)
        other = replay_cpu(closed_source(parallel), parallel, model.ltx, lambda fi,f: order.append(fi), after, timing)
        self.assertEqual(touched, other)
        self.assertEqual(after.summary(), before.summary())
        self.assertEqual(order, list(range(len(serial))))
        self.assertTrue(torch.equal(serial.frames, parallel.frames))
        self.assertTrue(parallel.closed)
        self.assertEqual(timing["replay_threads"], 2)
        for k in ["writer_block_s", "blend_worker_s", "window_open_s", "decode_read_s", "pipeline_s"]:
            self.assertGreater(timing[k], 0)

    def test_writer_failure_closes_decode(self):
        frames = Frames()
        def sink(fi, frame):
            if fi == 4:
                raise OSError("encode failed")
        with self.assertRaisesRegex(OSError, "encode failed"):
            replay_cpu(closed_source(frames), frames, CachedLtx(), sink, RegionStats(), {})
        self.assertTrue(frames.closed)

    def test_missing_clip_is_fatal(self):
        frames = Frames()
        model = CachedLtx()
        with patch.object(model, "restore_clip", side_effect=RuntimeError("missing clip")):
            with self.assertRaisesRegex(RuntimeError, "missing clip"):
                replay_cpu(closed_source(frames), frames, model, lambda *_: None, RegionStats(), {})
        self.assertTrue(frames.closed)

    @patch.dict(os.environ, LTEST_CRF="16")
    def test_x265_pool_size_and_decoded_pixels(self):
        os.environ.pop("LTEST_X265_POOLS", None)
        original = encoder_args("hevc", 0, None)
        os.environ["LTEST_X265_POOLS"] = "4"
        parallel = encoder_args("hevc", 0, None)
        self.assertIn("pools=2:frame-threads=2", original[-1])
        self.assertEqual(parallel, [s.replace("pools=2", "pools=4") for s in original])
        os.environ["LTEST_X265_POOLS"] = "17"
        with self.assertRaises(ValueError):
            encoder_args("hevc", 0, None)
        digests = []
        with tempfile.TemporaryDirectory() as name:
            for i, args in enumerate((original, parallel)):
                path = Path(name)/f"{i}.hevc"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                                "testsrc2=448x256:rate=30", "-frames:v", "30", *args,
                                "-bf", "0", "-g", "120", "-f", "hevc", str(path)], check=True)
                digests.append(subprocess.check_output([
                    "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                    "-f", "hash", "-hash", "sha256", "-"]))
        self.assertEqual(digests[0], digests[1])


if __name__ == "__main__":
    unittest.main()
