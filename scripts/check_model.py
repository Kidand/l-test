#!/usr/bin/env python3
"""Validate the real gated checkpoint, adapters and GPU on synthetic windows."""
import argparse
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"bin")]
os.environ.update(KUKKIRI_NVVIDEO="0", KUKKIRI_DEVICE="cuda", KUKKIRI_NATIVE_BF16="1",
                  KUKKIRI_LTX_KITCHEN="0", KUKKIRI_DETECTOR="v2", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def differences(reference, trial):
    """Bound temporary memory for full 96-frame, 512x512 BGR comparisons."""
    import numpy as np

    if reference.shape != trial.shape or reference.dtype != np.uint8 or trial.dtype != np.uint8:
        raise ValueError("Unexpected window layout or dtype")
    absolute, squared, peak = 0, 0, 0
    for a, b in zip(reference, trial, strict=True):
        delta = np.abs(a.astype(np.int16) - b)
        peak = max(peak, int(delta.max()))
        absolute += int(delta.sum())
        squared += int(np.square(delta, dtype=np.int32).sum(dtype=np.int64))
    psnr = 10 * math.log10(255**2 * reference.size / squared) if squared else math.inf
    return absolute / reference.size, peak, psnr


def check_windows(model, count, n, mixed=False):
    import numpy as np
    from kukkiri.geometry import LEAD, SEAM
    from cuda_transfer import Transfer

    rng = np.random.default_rng(42)

    def synthetic(frames):
        small = rng.integers(0, 256, (frames, 32, 32, 3), dtype=np.uint8)
        return small.repeat(16, axis=1).repeat(16, axis=2)

    clips = [synthetic(n - (i % 2 if mixed else 0)) for i in range(count)]
    leads = [None] * count
    caution = False
    for stage in ("first", "continuation"):
        start = time.perf_counter()
        stream = model._output_stream
        try:
            # Reference uses blocking transfers and an independent inference per item.
            model._output_stream = None
            serial = [model.restore_canvas(x, lead) for x, lead in zip(clips, leads, strict=True)]
        finally:
            model._output_stream = stream
        elapsed = time.perf_counter() - start
        for ref, clip in zip(serial, clips, strict=True):
            if ref.shape != clip.shape or ref.dtype != np.uint8 or ref.std() < 1.0:
                raise RuntimeError("LTX self-test failed: invalid serial output")
        if count > 1:
            start = time.perf_counter()
            with Transfer() as transfer:
                ticket = transfer.submit(list(zip(clips, leads, strict=True)))
                uploads, history = zip(*transfer.take(ticket))
                results = model.restore_batch(uploads, history)
                counters = transfer.stats()
                del uploads, history, ticket
            seconds = time.perf_counter() - start
            print(f"{stage}: lengths={list(map(len, clips))}, serial {elapsed:.2f}s, batch {seconds:.2f}s")
            print(f"  upload {counters}, cumulative GPU seconds {model.profile()}")
            for index, (ref, trial) in enumerate(zip(serial, results, strict=True)):
                mae, peak, psnr = differences(ref, trial)
                print(f"  item {index}: MAE={mae:.4f}/255 max={peak}/255 PSNR={psnr:.2f}dB")
                # A conservative diagnostic threshold, not a perceptual quality guarantee.
                caution |= mae > 2 or psnr < 35
            del results
        else:
            print(f"{stage}: {n} frames, serial {elapsed:.2f}s")
        if stage == "first":
            # Both paths receive the exact same history for the continuation test.
            leads = [r[-SEAM:][:LEAD].copy() for r in serial]
            clips = [np.concatenate([x[-SEAM:], synthetic(len(x)-SEAM)]) for x in clips]
        del serial
    if caution:
        raise SystemExit("Large synthetic serial/batch difference (MAE > 2 or PSNR < 35 dB). "
                         "Use --batch-size 1 for the original serial computation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2, help="Compare this many independent windows (1 = serial)")
    parser.add_argument("--frames", type=int, default=17, help="Frames per window; use 96 for the full-length test")
    parser.add_argument("--mixed-lengths", action="store_true", help="Alternate N and N-1 within one padded batch")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 8 or not 13 <= args.frames <= 96:
        parser.error("Expected --batch-size 1..8 and --frames 13..96.")
    if args.mixed_lengths and (args.batch_size < 2 or args.frames < 14 or args.frames % 8 == 2):
        parser.error("Choose two or more items where N and N-1 pad identically, e.g. --frames 96")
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
    try:
        check_windows(model, args.batch_size, args.frames, args.mixed_lengths)
    except torch.OutOfMemoryError:
        raise SystemExit("LTX self-test ran out of VRAM. Reduce --batch-size or use --batch-size 1.") from None
    print("RF-DETR and LTX-2.5 Dev BF16 + Kiyo v1.2 synthetic checks passed.")


if __name__=="__main__":
    main()
