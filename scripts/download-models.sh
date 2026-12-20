#!/usr/bin/env bash
# Download once before starting workers. Uses the local version's size and SHA-256 manifest.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -x .venv/bin/python ]] || { echo 'Run bash scripts/setup.sh first.' >&2; exit 1; }
[[ $# == 0 ]] || { echo 'Usage: bash scripts/download-models.sh' >&2; exit 2; }
export KUKKIRI_WEIGHTS_ROOT="${KUKKIRI_WEIGHTS_ROOT:-$PWD/weights}"
export KUKKIRI_DETECTOR=v2
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
.venv/bin/python scripts/fetch_bf16.py
.venv/bin/python - kiyo-ltx-v1.2 <<'PY'
import fcntl
import os
from pathlib import Path
import sys

from kukkiri import weights

if sys.platform != "linux":
    raise SystemExit("Use Linux to fetch CUDA weights. The Mac build uses a different VAE.")
model = sys.argv[1]
if model not in weights.MODELS:
    raise SystemExit("Unknown model. Available: " + ", ".join(weights.MODELS))
version = weights.version_of(model)
root = Path(os.environ["KUKKIRI_WEIGHTS_ROOT"]).expanduser().resolve()
dest = root / version
root.mkdir(parents=True, exist_ok=True)
with (root / ".download.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    print(f"{model} -> {dest}", flush=True)
    weights.download(dest, version=version, repair=True)
    bad = weights.verify(dest, version) + weights.missing(dest, version)
    if bad:
        raise SystemExit("Missing or damaged model files: " + ", ".join(bad))
    print(f"Verified {model} (size and SHA-256).")
PY
