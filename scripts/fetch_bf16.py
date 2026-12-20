#!/usr/bin/env python3
"""Fetch and authenticate the native, non-distilled LTX-2.5 22B Dev checkpoint."""

import argparse
import fcntl
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kukkiri.progress_ui import progress_enabled
from kukkiri.weights import file_sha256

REPO = "Lightricks/LTX-2.5"
FILE = "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
# Hugging Face model metadata, siblings[].lfs.sha256, not the Xet object ID.
REVISION = "69ecadd4932572caf956135d41cbcdbd697aa442"
SIZE = 42_018_190_584
SHA256 = "792a2bad501ca03262c0bc2ce7a2949e85b142ce18e30894aad5bc849c8e7584"
TARGET = Path("shared/ltx-2.5-22b-dev/transformer-bf16.safetensors")


def verify(path: Path) -> None:
    if not path.is_file() or path.stat().st_size != SIZE:
        raise SystemExit(f"Expected the official Dev BF16 transformer ({SIZE:,} bytes).")
    print("Checking the full SHA-256 digest...", flush=True)
    if file_sha256(path) != SHA256:
        raise SystemExit("BF16 file failed SHA-256 verification. Check its origin and revision.")


def download(folder: Path) -> Path:
    # Never forward a gated-repo token to a configured third-party mirror.
    os.environ.update(HF_ENDPOINT="https://huggingface.co", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_XET="1", HF_HUB_VERBOSITY="error", HF_DEBUG="0")
    # Reuse the Hub's native download bar, including its resumed byte count.
    # These switches must be set before the first import of huggingface_hub.
    if not progress_enabled():
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    elif not sys.stderr.isatty():
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
        os.environ["TQDM_POSITION"] = "-1"
    logging.disable(logging.CRITICAL)
    from huggingface_hub import get_token, hf_hub_download

    if not get_token():
        raise SystemExit(f"Accept access at https://huggingface.co/{REPO}, then run "
                         "'.venv/bin/hf auth login' or set HF_TOKEN with read permission.")
    # Persistent staging lets huggingface_hub resume .incomplete files. The
    # verified file is renamed on this same filesystem, not copied a second time.
    staging = folder / ".bf16-download"
    print("Fetching the gated BF16 checkpoint (42.02 GB). Rerun to resume.", flush=True)
    try:
        return Path(hf_hub_download(
            repo_id=REPO, filename=FILE, revision=REVISION, token=True,
            endpoint="https://huggingface.co", local_dir=staging,
            force_download=(staging / FILE).is_file(),
        ))
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise SystemExit(f"Access denied. Accept the terms at https://huggingface.co/{REPO} "
                             "and check that this account's token can read gated models.") from None
        raise SystemExit(f"BF16 download failed ({type(exc).__name__}). Check network, "
                         "disk space and HF access, then rerun to resume.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", type=Path, help="Install an existing official checkpoint without network access.")
    mode.add_argument("--verify-only", action="store_true", help="Check the installed checkpoint offline.")
    args = parser.parse_args()
    root = Path(os.environ.get("KUKKIRI_WEIGHTS_ROOT") or ROOT / "weights").expanduser().resolve()
    target = root / TARGET
    if args.verify_only:
        verify(target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with (root / ".download.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists() and args.local is None:
                verify(target)
            elif args.local is not None:
                source = args.local.expanduser().resolve(strict=True)
                verify(source)
                if source != target.resolve():
                    # Keep the user's original intact; avoid a second 42 GB copy
                    # when the source and model directory share a filesystem.
                    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                        tmp = Path(staging) / "bf16.part"
                        try:
                            os.link(source, tmp)
                        except OSError:
                            shutil.copyfile(source, tmp)
                            verify(tmp)
                        tmp.replace(target)
            else:
                path = download(target.parent)
                verify(path)
                path.replace(target)
    print(f"Verified {REPO} Dev BF16 ({SHA256}).")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except OSError as exc:
        sys.exit(f"File operation failed ({type(exc).__name__}). Check model path, free space and permissions.")
