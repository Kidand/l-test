#!/usr/bin/env python3
"""Check the actual CUDA operations used by Kukkiri without opening user media."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def check_video_tools():
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise SystemExit(f"{name} not on PATH.")
    listing = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    encoders = {columns[1] for line in listing.splitlines() if len(columns := line.split()) > 1}
    if "libx265" not in encoders:
        raise SystemExit("FFmpeg must include the libx265 CPU encoder for HEVC on H100.")
    for args, flag in [(["-h","full"],"-fps_mode"), (["-h","demuxer=hevc"],"framerate")]:
        help_text = subprocess.check_output(["ffmpeg", "-hide_banner", *args],
                                            stderr=subprocess.STDOUT, text=True)
        if flag not in help_text:
            raise SystemExit("Use FFmpeg 6+ with -fps_mode and the raw HEVC demuxer.")
    print("FFmpeg / ffprobe / libx265: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", type=int, help="Require this many visible CUDA GPUs.")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    check_video_tools()
    import torch
    from torchvision.ops import deform_conv2d
    from rfdetr import RFDETRSegMedium
    from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
    from ltx_core.model.video_vae.memory_efficient_decode import disable_memory_efficient_decode
    from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder
    from ltx_pipelines.utils.blocks.diffusion_stage import _build_state
    from ltx_pipelines.utils.samplers import _step_state
    from kukkiri.ltx import LtxRestorer

    if not torch.cuda.is_available() or not torch.version.cuda:
        raise SystemExit("CUDA unavailable. Check NVIDIA driver, CUDA_VISIBLE_DEVICES and container GPU access.")
    n = torch.cuda.device_count()
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}, GPUs: {n}")
    if args.expect is not None and args.expect != n:
        raise SystemExit(f"Expected {args.expect} visible GPUs, found {n}.")
    for index in range(n):
        with torch.cuda.device(index), torch.inference_mode():
            gpu = torch.cuda.get_device_properties(index)
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise SystemExit(f"GPU {index} has no native BF16 support.")
            x = torch.ones((64, 64), device="cuda", dtype=torch.int8)
            if torch._int_mm(x, x.T)[0, 0].item() != 64:
                raise SystemExit(f"GPU {index} failed the INT8 check.")
            y = x.bfloat16()
            if (y @ y.T)[0, 0].item() != 64:
                raise SystemExit(f"GPU {index} failed the BF16 check.")
            deform_conv2d(torch.zeros(1, 8, 8, 8, device="cuda"),
                          torch.zeros(1, 18, 6, 6, device="cuda"),
                          torch.zeros(8, 8, 3, 3, device="cuda"))
            torch.cuda.synchronize()
            print(f"GPU {index}: {gpu.name}, {gpu.total_memory/2**30:.1f} GiB, INT8 / BF16 / torchvision OK")


if __name__ == "__main__":
    main()
