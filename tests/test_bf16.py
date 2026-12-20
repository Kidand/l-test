"""Verify tensor selection and LoRA arithmetic on tiny synthetic CPU inputs."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from safetensors.torch import save_file
from kukkiri.ltx import _native_video_state, _merge_adapter


class TestNative(unittest.TestCase):
    def test_load_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            native = Path(tmp) / "native.safetensors"
            lora = Path(tmp) / "adapter.safetensors"
            weight = torch.arange(12, dtype=torch.bfloat16).view(4,3)
            scale = torch.ones(4, dtype=torch.float32)
            save_file({"model.diffusion_model.proj.weight":weight,
                       "model.diffusion_model.scale_shift_table":scale,
                       "model.diffusion_model.audio_other":torch.zeros(10)}, native)
            save_file({"diffusion_model.proj.lora_A.weight":torch.ones(2,3,dtype=torch.bfloat16),
                       "diffusion_model.proj.lora_B.weight":torch.ones(4,2,dtype=torch.bfloat16)},lora)
            expected={"proj.weight":weight,"scale_shift_table":scale}
            state=_native_video_state(native,expected,torch.device("cpu"))
            self.assertEqual(set(state),set(expected))
            self.assertEqual(state["scale_shift_table"].dtype,torch.float32)
            _merge_adapter(state,lora,1.0,torch.device("cpu"))
            torch.testing.assert_close(state["proj.weight"],weight+2)
            with self.assertRaises(ValueError):
                _native_video_state(native,{"proj.weight":torch.ones(5,3)},torch.device("cpu"))
            save_file({"proj.weight":weight.to(torch.int8)},native)
            with self.assertRaises(ValueError):
                _native_video_state(native,{"proj.weight":weight},torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
