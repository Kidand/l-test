#!/usr/bin/env python3
"""Validate the real gated checkpoint, adapters and GPU before a long batch."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"bin")]
os.environ.update(KUKKIRI_NVVIDEO="0", KUKKIRI_DEVICE="cuda", KUKKIRI_NATIVE_BF16="1",
                  KUKKIRI_LTX_KITCHEN="0", KUKKIRI_DETECTOR="v2", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def main():
    import torch
    import numpy as np
    from fetch_bf16 import TARGET, verify
    from kukkiri import weights
    from kukkiri.ltx import LtxRestorer, Int8Linear
    from rf_scan import detector
    root = Path(os.environ.get("KUKKIRI_WEIGHTS_ROOT", ROOT/"weights")).expanduser().resolve()
    verify(root/TARGET)
    folder = root/"ltx-v1.2"
    if weights.missing(folder,"ltx-v1.2") or weights.verify(folder,"ltx-v1.2"):
        raise SystemExit("Kiyo files missing or damaged. Run bash scripts/download-models.sh.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("CUDA with native BF16 is required.")
    net = detector({"height":1080})
    result = net.detect_frames([np.zeros((384,384,3),np.uint8)])
    if len(result)!=1:
        raise RuntimeError("RF-DETR self-test failed.")
    del net, result
    torch.cuda.empty_cache()
    model = LtxRestorer(folder,version="ltx-v1.2",compile=False,resident_blocks=None)
    if any(isinstance(m,Int8Linear) for m in model.model.modules()):
        raise RuntimeError("Unexpected INT8 projection in the Dev model")
    n=9
    clip=np.random.default_rng(42).integers(0,256,(n,32,32,3),dtype=np.uint8)
    clip=clip.repeat(16,axis=1).repeat(16,axis=2)
    out=model.restore_canvas(clip)
    if out.shape!=clip.shape or out.dtype!=np.uint8 or out.std()<1.0:
        raise RuntimeError("LTX self-test failed: invalid output")
    print(f"RF-DETR and LTX-2.5 Dev BF16 + Kiyo v1.2 loaded. Synthetic {n}-frame check passed.")


if __name__=="__main__":
    main()
