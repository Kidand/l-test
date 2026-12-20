"""Synthetic H2D tests. Run this file directly on a GPU for the real stream test."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from cuda_transfer import Transfer


def batch():
    x = np.arange(6 * 32 * 32 * 3, dtype=np.uint8).reshape(6, 32, 32, 3)
    return [(x, None), (x[:, ::-1], x[:2, ::2, ::2])]


@contextmanager
def simulated():
    """Real packing and view creation, with CUDA stream calls recorded on CPU."""
    real_empty = torch.empty
    transfer = Mock(device=torch.device("cuda:0"))
    consumer = Mock()
    def empty(size, *, dtype, device, pin_memory=False):
        assert pin_memory == (device == "cpu")
        return real_empty(size, dtype=dtype, device="cpu")
    with patch.object(torch.cuda, "is_available", return_value=True), \
            patch.object(torch.cuda, "Stream", return_value=transfer), \
            patch.object(torch.cuda, "stream", return_value=nullcontext()), \
            patch.object(torch.cuda, "current_stream", return_value=consumer), \
            patch.object(torch.cuda, "Event", side_effect=lambda: Mock(**{"query.return_value": False})), \
            patch.object(torch.Tensor, "record_stream") as record, \
            patch.object(torch, "empty", side_effect=empty):
        yield transfer, consumer, record


class TransferTests(unittest.TestCase):
    def test_cpu_and_disabled_leave_inputs_untouched(self):
        data = batch()
        with patch.object(torch.cuda, "Stream", side_effect=AssertionError):
            for t in (Transfer("cpu"), Transfer(enabled=False)):
                with t:
                    self.assertIs(t.take(t.submit(data)), data)
                    self.assertFalse(t.stats()["h2d_enabled"])
                    self.assertEqual(t.stats()["h2d_batches"], 0)
                with self.assertRaises(RuntimeError):
                    t.submit(data)

    def test_views_wait_for_their_own_event_and_keep_storage_alive(self):
        with simulated() as (stream, consumer, record), tempfile.TemporaryDirectory() as tmp:
            with Transfer() as t, ThreadPoolExecutor(1) as pool:
                path = Path(tmp) / "synthetic.npy"
                np.save(path, batch()[0][0])
                originals = batch() + [(np.load(path, mmap_mode="r"), None)]
                first = pool.submit(t.submit, originals).result()
                host = weakref.ref(t._pending[0][1])
                second = pool.submit(t.submit, batch()).result()
                self.assertIsNotNone(host())
                self.assertEqual(t.stats()["h2d_batches"], 2)
                size = sum(a.nbytes for pair in originals + batch() for a in pair if a is not None)
                self.assertEqual(t.stats()["h2d_bytes"], size)
                first.ready.record.assert_called_once_with(stream)
                outputs = t.take(first)
                consumer.wait_event.assert_called_once_with(first.ready)
                record.assert_called_once_with(consumer)
                self.assertIsNot(first.ready, second.ready)
                self.assertEqual(len(outputs), len(originals))
                for pair, expected in zip(outputs, originals):
                    for a, b in zip(pair, expected):
                        if b is None:
                            self.assertIsNone(a)
                        else:
                            np.testing.assert_array_equal(a.numpy(), b)
                            self.assertEqual(a.dtype, torch.uint8)
                            self.assertTrue(a.is_contiguous())
                stream.synchronize.assert_not_called()
                first.ready.query.return_value = True
                pool.submit(t.submit, batch()).result()
                self.assertIs(t._pending[0][0], second.ready)
            stream.synchronize.assert_called_once()
            self.assertFalse(t._pending)

    def test_oom_fallback_keeps_inflight_tickets_and_original_arrays(self):
        for failure in (torch.OutOfMemoryError(), RuntimeError("CUDA error: out of memory"),
                        RuntimeError("Need to provide pin_memory allocator")):
            with self.subTest(error=type(failure)), simulated(), Transfer() as t:
                data = batch()
                ready = t.submit(data)
                with patch("cuda_transfer._stage", side_effect=failure) as allocate:
                    fallback = t.submit(data)
                    self.assertIs(t.take(fallback), data)
                    self.assertIs(t.take(t.submit(data)), data)
                    allocate.assert_called_once()
                self.assertEqual(t.stats()["h2d_fallbacks"], 2)
                self.assertFalse(t.stats()["h2d_enabled"])
                self.assertTrue(torch.is_tensor(t.take(ready)[0][0]))

    def test_invalid_inputs_and_driver_errors_surface(self):
        with simulated(), Transfer() as t:
            with self.assertRaises(ValueError):
                t.submit([(np.zeros((3,4), np.float16), None)])
            with patch("cuda_transfer._stage", side_effect=RuntimeError("illegal memory access")):
                with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                    t.submit(batch())
            self.assertTrue(t.stats()["h2d_enabled"])

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
    def test_real_cuda_copy_with_separate_producer_and_consumer(self):
        with Transfer() as transfer, ThreadPoolExecutor(1) as pool:
            stream = torch.cuda.Stream()
            data = batch()
            data[0][0].flags.writeable = False
            copies = []
            for _ in range(3):
                ticket = pool.submit(transfer.submit, data).result()
                with torch.cuda.stream(stream):
                    inputs = transfer.take(ticket)
                    self.assertTrue(inputs[0][0].is_cuda)
                    copies.extend(a.clone() for pair in inputs for a in pair if a is not None)
                    del inputs, ticket
            stream.synchronize()
            self.assertEqual(transfer.stats()["h2d_batches"], 3)
            expected = [x for pair in data for x in pair if x is not None] * 3
            for a, b in zip(copies, expected, strict=True):
                np.testing.assert_array_equal(a.cpu().numpy(), b)


if __name__ == "__main__":
    unittest.main()
