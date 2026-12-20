"""Test LTX batch boundaries with tiny CPU tensors, no CUDA, weights or videos."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kukkiri.ltx import LtxRestorer, SIGMAS


@dataclass(frozen=True)
class Mask:
    tensor: torch.Tensor
    values: torch.Tensor
    zero_index: int = 0

    def with_same_values(self, tensor):
        return replace(self, tensor=tensor)


@dataclass(frozen=True)
class State:
    latent: torch.Tensor
    clean_latent: torch.Tensor
    denoise_mask: Mask
    positions: torch.Tensor
    keyframes_mask: torch.Tensor
    attention_mask: torch.Tensor | None


class ToyRestorer(LtxRestorer):
    """Stub only the two VAE boundaries and the external pipeline dependencies."""
    def __init__(self):
        self.device = torch.device("cpu")
        self.context = torch.arange(12, dtype=torch.bfloat16).view(1, 3, 4)
        self.model = self
        self.calls = []
        self._warming = True

    def _prepare_window(self, crops, lead):
        value = int(crops[0, 0, 0, 0])
        marker = 0 if lead is None else int(lead[0, 0, 0, 0])
        latent = torch.full((1, 2, 4), value, dtype=torch.bfloat16)
        clean = torch.full_like(latent, marker)
        mask = Mask(torch.tensor([[[1.0], [0.0]]]), torch.tensor([0.0, 1.0]))
        pos = torch.full((1, 3, 2, 2), value)
        key = torch.full((1, 2, 1), marker)
        attn = None if lead is None else torch.full((1, 2, 2), value + marker)
        return State(latent, clean, mask, pos, key, attn), None, None, None

    def _decode_window(self, state, tools, tiles, generator, n):
        return state.latent.float().numpy()


class Denoiser:
    def __call__(self, model, state, audio, sigmas, i, context, a_context):
        model.calls.append((state, i, sigmas, context))
        return SimpleNamespace(denoised=state.latent + state.clean_latent), None


@contextmanager
def dependencies():
    # Restore only stubbed symbols. PyTorch lazily registers other modules
    # during a forward and removing those can cause duplicate operator errors.
    modules = {
        "ltx_core.components.diffusion_steps": SimpleNamespace(EulerDiffusionStep=object),
        "ltx_pipelines.utils.denoisers": SimpleNamespace(SimpleDenoiser=Denoiser),
        "ltx_pipelines.utils.samplers": SimpleNamespace(
            _step_state=lambda state, x, *_: replace(state, latent=x)),
    }
    previous = {key: sys.modules.get(key) for key in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for key, module in previous.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.restorer = ToyRestorer()
        self.crops = [np.full((17, 32, 32, 3), n, np.uint8) for n in (1, 7, 13)]
        self.leads = [np.full((9, 32, 32, 3), n, np.uint8) for n in (11, 3, 5)]

    def test_batch_calls_once_per_sigma_and_preserves_each_row(self):
        for leads in ([None] * 3, self.leads):
            with self.subTest(with_lead=leads[0] is not None), dependencies():
                m = self.restorer
                single = [m.restore_canvas(x, y) for x, y in zip(self.crops, leads)]
                m.calls.clear()
                batch = m.restore_batch(self.crops, leads)
                np.testing.assert_array_equal(batch, single)
                self.assertEqual(len(m.calls), len(SIGMAS) - 1)
                for i, (state, step, sigmas, context) in enumerate(m.calls):
                    self.assertEqual(i, step)
                    self.assertTrue(torch.equal(sigmas, torch.tensor(SIGMAS)))
                    self.assertEqual(state.latent.dtype, torch.bfloat16)
                    self.assertEqual(state.latent.shape, (3, 2, 4))
                    self.assertEqual(state.positions.shape, (3, 3, 2, 2))
                    self.assertEqual(state.positions[:, 0, 0, 0].tolist(), [1, 7, 13])
                    self.assertEqual(state.denoise_mask.tensor.shape, (3, 2, 1))
                    self.assertEqual(state.denoise_mask.values.tolist(), [0.0, 1.0])
                    self.assertEqual(state.denoise_mask.zero_index, 0)
                    self.assertEqual(state.keyframes_mask.shape, (3, 2, 1))
                    if leads[0] is None:
                        self.assertIsNone(state.attention_mask)
                    else:
                        self.assertEqual(state.keyframes_mask[:, 0, 0].tolist(), [11, 3, 5])
                        self.assertEqual(state.attention_mask[:, 0, 0].tolist(), [12, 10, 18])
                    self.assertTrue(torch.equal(context, m.context.repeat(3, 1, 1)))
                reversed_batch = m.restore_batch(self.crops[::-1], leads[::-1])
                np.testing.assert_array_equal(reversed_batch, single[::-1])

    def test_layout_checks_and_singleton(self):
        m = self.restorer
        self.assertEqual(m.restore_batch([]), [])
        with patch.object(m, "restore_canvas", return_value=42) as restore:
            self.assertEqual(m.restore_batch(self.crops[:1]), [42])
            restore.assert_called_once_with(self.crops[0], None)
        for crops, leads in ((self.crops, [None]), (self.crops, [None, *self.leads[:2]]),
                             (self.crops, [*self.leads[:2], self.leads[2][:1]]),
                             ([self.crops[0], self.crops[1][:1]], None)):
            with self.assertRaises(ValueError):
                m.restore_batch(crops, leads)

    def test_worker_can_retry_smaller_batch(self):
        with patch.object(self.restorer, "_denoise", side_effect=torch.OutOfMemoryError):
            with self.assertRaises(torch.OutOfMemoryError):
                self.restorer.restore_batch(self.crops)


if __name__ == "__main__":
    unittest.main()
