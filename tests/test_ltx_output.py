"""No weights or media. Also exercise real D2H copies when CUDA is available."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kukkiri import ltx


@dataclass
class _State:
    latent: torch.Tensor


class _Toy(ltx.LtxRestorer):
    """Use actual group, output conversion, validation and transfer methods."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.context = torch.ones((1, 2, 4), device=device, dtype=torch.bfloat16)
        self.vae_dtype = torch.bfloat16
        self.resident_blocks = None
        self._warming = True
        self.decoder = self
        self.parts = 1
        self.invalid = None
        self.index = 0

    def _prepare_window(self, crops, lead):
        pad = ltx.pad_len(len(crops)) - len(crops)
        if pad:
            crops = torch.cat((crops, crops[-1:].expand(pad,-1,-1,-1)))
        return _State(crops[None]), self, None, torch.Generator(device=self.device).manual_seed(ltx.SEED)

    def _denoise(self, state, count):
        result = state.latent.to(self.vae_dtype)
        if self.invalid == "latent":
            result[-1].fill_(float("nan"))
        return result

    def clear_conditioning(self, state):
        return state

    def unpatchify(self, state):
        return state

    def decode_video(self, latent, tiles, generator):
        self.index += 1
        if self.invalid == "oom" and self.index == 2:
            raise torch.OutOfMemoryError("synthetic OOM")
        self.assert_dtype = latent.dtype
        frames = (latent[0].float() - 16) / 219
        noise = torch.rand(frames.shape, device=self.device, generator=generator) * .005
        frames = (frames + noise).to(self.vae_dtype)
        if self.invalid == "frames" and self.index == 2:
            frames.fill_(float("inf"))
        yield from frames.chunk(self.parts)


def _stack(states):
    return replace(states[0], latent=torch.cat([s.latent for s in states]))


@contextmanager
def _cpu_stream():
    # Emulate only CUDA storage and streams. No GPU access in this context.
    original = torch.empty
    stream = Mock()
    with patch.object(torch, "empty", side_effect=lambda *a, **kw: original(*a, **dict(kw, pin_memory=False))), \
            patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "stream", return_value=nullcontext()), \
            patch.object(torch.Tensor, "record_stream"), patch.object(ltx, "_pin_budget", return_value=1 << 30):
        yield stream


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ltx, "_stack_states", _stack))

    def check_outputs(self, device, stream):
        m = _Toy(device)
        for count, parts in ((1, 1), (3, 2)):
            clips = [torch.randint(256, (9, 32, 48, 3), device=device, dtype=torch.uint8) for _ in range(count)]
            m.parts = parts
            m._output_stream = None
            with patch.object(m, "_drain", wraps=m._drain) as drain:
                reference = m.restore_batch(clips)
                self.assertEqual(drain.call_count, count)
                drain.reset_mock()
                m._output_stream = stream
                result = m.restore_batch(clips)
                drain.assert_not_called()
                self.assertEqual(m.assert_dtype, torch.bfloat16)
            # Returning NumPy buffers must never silently recycle storage that
            # the caller still owns when another batch runs.
            m.restore_batch([torch.zeros_like(x) for x in clips])
            for a, b in zip(reference, result, strict=True):
                self.assertTrue(b.flags.c_contiguous)
                self.assertEqual(b.dtype, np.uint8)
                np.testing.assert_array_equal(a, b)

    def test_overlap_parity_and_one_wait_per_batch(self):
        with _cpu_stream() as stream:
            self.check_outputs("cpu", stream)
            self.assertEqual(stream.synchronize.call_count, 4)
            self.assertEqual(stream.wait_stream.call_count, 8)

    def test_native_temporal_bucket_keeps_per_item_length_and_output(self):
        with _cpu_stream() as stream:
            m = _Toy("cpu")
            clips = [torch.randint(256, (n, 12, 20, 3), dtype=torch.uint8) for n in (10, 17, 13)]
            with patch.object(m, "_drain"):
                expected = [m.restore_canvas(x) for x in clips]
            m._output_stream = stream
            actual = m.restore_batch(clips)
            self.assertEqual([len(a) for a in actual], [10, 17, 13])
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                m.restore_batch([clips[0], clips[1][:9]])
            lead = clips[1][:11]
            with self.assertRaises(ValueError):
                m.restore_batch([clips[1], clips[0]], [lead, lead])

    def test_invalid_values_and_oom_never_publish_partial_results(self):
        for invalid, message in (("latent", "decoder input"), ("frames", "decoded frames"), ("oom", "synthetic OOM")):
            with self.subTest(invalid=invalid), _cpu_stream() as stream:
                m = _Toy("cpu")
                m.invalid, m._output_stream = invalid, stream
                with self.assertRaisesRegex(RuntimeError, message):
                    m.restore_batch([torch.zeros((4, 8, 8, 3), dtype=torch.uint8)]*2)
                stream.synchronize.assert_called_once()

    def test_pin_failure_respects_budget_and_fallback(self):
        m = _Toy("cpu")
        m._output_stream = Mock()
        clips = [torch.zeros((4, 8, 8, 3), dtype=torch.uint8)]*2
        with patch.object(ltx, "_pin_budget", return_value=1):
            self.assertIsNone(m._output_batch(clips))
        with patch.object(ltx, "_pin_budget", return_value=1 << 20), \
                patch.object(ltx, "_OutputBatch", side_effect=torch.OutOfMemoryError), \
                patch.object(m, "_drain"), self.assertLogs(ltx.logger, level="WARNING"):
            self.assertEqual(len(m.restore_batch(clips)), 2)
            self.assertIsNone(m._output_stream)

    def test_denoise_schedule_and_bounded_context_cache(self):
        m = _Toy("cpu")
        large, host, device = m._denoise_inputs(4)
        small, host2, device2 = m._denoise_inputs(2)
        self.assertEqual(large.data_ptr(), small.data_ptr())
        self.assertIs(host, host2)
        self.assertIs(device, device2)
        self.assertIs(m._denoise_inputs(1)[0], m.context)
        torch.testing.assert_close(small, m.context.repeat(2, 1, 1))
        torch.testing.assert_close(host, torch.tensor(ltx.SIGMAS))

    def test_profile_counts_only_completed_batches_without_an_extra_wait(self):
        m = _Toy("cpu")
        self.assertEqual(m.profile(), {})
        with _cpu_stream() as stream, patch.object(torch.cuda, "Event") as event:
            event.return_value.elapsed_time.return_value = 5.0  # CUDA milliseconds
            m._output_stream = stream
            m._timings = dict(vae_encode_s=0., dit_s=0., vae_decode_s=0., d2h_s=0.)
            clips = [torch.zeros((4, 8, 8, 3), dtype=torch.uint8)]*2
            m.restore_batch(clips)
            event.assert_not_called()  # Warmup.
            m._warming = False
            m.restore_batch(clips)
            m.restore_batch(clips)
            m.invalid = "latent"
            with self.assertRaisesRegex(RuntimeError, "decoder input"):
                m.restore_batch(clips)
            self.assertEqual(stream.synchronize.call_count, 4)
            self.assertEqual(m.profile(), dict(vae_encode_s=.01, dit_s=.01, vae_decode_s=.01, d2h_s=.02))
            event.return_value.synchronize.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_real_cuda_copies_on_separate_streams(self):
        copy = torch.cuda.Stream()
        with torch.cuda.stream(torch.cuda.Stream()):
            self.check_outputs("cuda", copy)
            m = _Toy("cuda")
            m._warming = False
            m._output_stream = copy
            m._timings = dict(vae_encode_s=0., dit_s=0., vae_decode_s=0., d2h_s=0.)
            clips = [torch.ones((9, 512, 512, 3), device="cuda", dtype=torch.uint8)]*2
            m.restore_batch(clips)
            self.assertGreater(m.profile()["d2h_s"], 0)
            self.assertGreater(m.profile()["vae_decode_s"], 0)
            m.index, m.invalid = 0, "frames"
            with self.assertRaisesRegex(RuntimeError, "decoded frames"):
                m.restore_batch(clips)


if __name__ == "__main__":
    unittest.main()
