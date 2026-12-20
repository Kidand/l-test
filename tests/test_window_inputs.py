"""CPU-only crop and overlap parity checks using a generated B-frame video."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
from window_inputs import DecoderPool, chain_rects, prepare_window
from window_plan import Window
from kukkiri.geometry import LEAD, keep_lead, lead_canvas
from kukkiri.video_io import TO_BGR


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class WindowInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(1)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.src = Path(directory.name) / "synthetic.mp4"
        cls.meta = dict(width=640, height=360, frames=240, fps=30, matrix="bt709")
        cls.offset = 7
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "testsrc2=size=640x360:duration=8:rate=30", "-c:v", "libx264",
                        "-bf", "3", "-g", "45", "-pix_fmt", "yuv420p", str(cls.src)], check=True)

    def full_frames(self, window, matrix):
        """Decode from frame zero like the serial path, then select the test span."""
        import torch

        convert = TO_BGR.replace("bt601", "bt709") if matrix == "bt709" else TO_BGR
        trim = f"trim=start_frame={self.offset+window.start}:end_frame={self.offset+window.end+1}"
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-filter_threads", "1",
            "-i", str(self.src), "-map", "0:v:0", "-fps_mode", "passthrough",
            "-vf", f"{convert},{trim}", "-f", "rawvideo", "-"])
        data = np.frombuffer(raw, np.uint8).reshape(window.length, 360, 640, 3).copy()
        return dict(zip(window.frames, torch.from_numpy(data)))

    def test_nonzero_segment_and_odd_offsets(self):
        for matrix, rect in [("bt709", (3, 5, 542, 356)), ("unknown", (91, 179, 322, 330))]:
            with self.subTest(matrix=matrix):
                window = Window(5, 31, 47, rect)
                expected = window.canvas(self.full_frames(window, matrix)).crops
                crops, lead = prepare_window(self.src, dict(self.meta, matrix=matrix), self.offset,
                                             window, None, None)
                self.assertIsNone(lead)
                self.assertTrue(crops.flags.c_contiguous)
                np.testing.assert_array_equal(crops, expected.numpy())

    def test_moving_window_lead_matches_native(self):
        prior = Window(2, 0, 95, (7, 15, 240, 335))
        window = Window(2, 84, 100, (113, 7, 552, 200), prior.key)
        frames = self.full_frames(window, self.meta["matrix"])
        previous = self.src.with_suffix(".npy")
        # Unique input for each prefix frame and row to catch both spatial and temporal errors.
        data = np.lib.format.open_memmap(previous, mode="w+", dtype=np.uint8, shape=(96,512,512,3))
        for k in range(84, 84+LEAD):
            data[k] = ((np.arange(512)[:,None,None] + k) % 256).astype(np.uint8)
        data.flush()
        native = window.canvas(frames)
        expected = lead_canvas(keep_lead(prior.layout(), data), native, frames, 512)
        crops, lead = prepare_window(self.src, self.meta, self.offset, window, prior, previous)
        np.testing.assert_array_equal(crops, native.crops.numpy())
        np.testing.assert_array_equal(lead, expected.numpy())

    def test_invalid_or_missing_predecessor_rejected(self):
        window = Window(3, 84, 100, (10,10,100,100), (3,0))
        with self.assertRaises(ValueError):
            prepare_window(self.src,self.meta,self.offset,window,None,None)
        bad = Window(9, 0, 95, (10,10,100,100))
        with self.assertRaises(ValueError):
            prepare_window(self.src,self.meta,self.offset,window,bad,self.src.with_suffix(".npy"))

    def test_persistent_decoder_matches_individual_seeks(self):
        first = Window(0,0,95,(23,7,538,329))
        mid = Window(0,84,179,(34,19,583,341),first.key)
        last = Window(0,168,185,(27,4,506,320),mid.key)
        crops = chain_rects([first,mid,last])
        self.assertEqual(crops, {first.key:(23,4,583,341), mid.key:(23,4,583,341)})
        path = self.src.with_name("prior.npy")
        cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(96,512,512,3))
        cache[84:84+LEAD] = np.arange(LEAD, dtype=np.uint8)[:,None,None,None]*19
        cache.flush()
        with DecoderPool(self.src, self.meta) as pool:
            for window, prev in [(first,None),(mid,first),(last,mid)]:
                args = (self.src,self.meta,self.offset,window,prev,path if prev else None)
                expected, lead = prepare_window(*args)
                actual, reused = prepare_window(*args, decoder_pool=pool, decode_rect=crops.get(window.key))
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(reused, lead)
            self.assertEqual((pool.hits,pool.misses), (2,1))
            self.assertFalse(pool._idle)

    def test_pool_limits_and_parallel_segment_isolation(self):
        head = Window(1,0,95,(2,22,130,69))
        tail = Window(1,84,109,(13,24,124,70),head.key)
        rects = chain_rects([head,tail])
        offsets = (0,120)
        with DecoderPool(self.src, self.meta, capacity=2) as pool, ThreadPoolExecutor(2) as executor:
            def read(offset, window):
                with pool.reader(offset, window, rects.get(window.key)) as chunks:
                    return np.concatenate([data for _,data in chunks])
            for window in (head,tail):
                futures = [executor.submit(read, offset, window) for offset in offsets]
                for offset, future in zip(offsets,futures):
                    with DecoderPool(self.src,self.meta) as independent:
                        with independent.reader(offset,window,None) as chunks:
                            np.testing.assert_array_equal(future.result(), np.concatenate([data for _,data in chunks]))
            self.assertEqual((pool.hits,pool.misses),(2,2))
        with DecoderPool(self.src, self.meta, capacity=1) as pool:
            def run_head(offset):
                with pool.reader(offset,head,rects[head.key]) as chunks:
                    self.assertEqual(sum(len(data) for _,data in chunks),96)
                return next(iter(pool._idle.values())).proc
            evicted = run_head(0)
            retained = run_head(120)
            self.assertIsNotNone(evicted.poll())
        self.assertIsNotNone(retained.poll())

    def test_chain_crop_caps_and_split(self):
        head = Window(1,0,95,(2,22,130,69))
        tail = Window(1,84,179,(13,24,124,70),head.key)
        jump = Window(1,168,263,(390,20,498,71),tail.key)
        end = Window(1,252,300,(380,24,499,70),jump.key)
        self.assertEqual(chain_rects([head,tail,jump,end]),
                         {head.key:(2,22,130,70), jump.key:(380,20,499,71)})
        large = Window(2,0,95,(0,0,3840,2160))
        large_next = Window(2,84,179,large.rect,large.key)
        self.assertEqual(chain_rects([large, large_next]), {})


if __name__ == "__main__":
    unittest.main()
