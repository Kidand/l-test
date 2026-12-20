#!/usr/bin/env bash
# Kukkiri's Linux CUDA pins, without the optional TensorRT / NVENC stack.
# https://github.com/treehog2/kukkiri/tree/main/packaging/linux
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == Linux ]] || fail "This installer targets Linux NVIDIA hosts."
case "$(uname -m)" in
    x86_64|aarch64) ;;
    *) fail "Expected an x86_64 or aarch64 Linux host." ;;
esac
for tool in nvidia-smi ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || fail "Install $tool and make it available on PATH."
done
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p' || true)"
major="${driver%%.*}"
cuda="${LTEST_CUDA:-auto}"
case "$cuda" in
    auto)
        if [[ "$major" =~ ^[0-9]+$ && "$major" -ge 580 ]]; then
            cuda=cu130
        else
            cuda=cu126
            echo "Warning: driver ${driver:-unknown}. Selecting CUDA 12.6 wheels. GPU self-test follows installation." >&2
        fi
        ;;
    cu126|cu130) ;;
    *) fail "Set LTEST_CUDA to auto, cu126 or cu130." ;;
esac
echo "NVIDIA driver ${driver:-unknown}, PyTorch wheel index $cuda"

python="${PYTHON:-python3.12}"
if [[ -z "${PYTHON:-}" ]] && ! command -v "$python" >/dev/null; then
    python=python3
fi
command -v "$python" >/dev/null || fail "Install Python 3.12 or set PYTHON=/path/to/python3.12."
check_python() {
    "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' ||
        fail "Please use Python 3.12 for this pinned environment. Check PYTHON and .venv."
}
if [[ ! -x .venv/bin/python ]]; then
    check_python "$python"
    "$python" -m venv .venv || fail "Install the python3.12-venv package and retry."
fi
python="$PWD/.venv/bin/python"
check_python "$python"
if ! command -v cc >/dev/null || ! "$python" -c 'import pathlib,sysconfig; assert (pathlib.Path(sysconfig.get_path("include"))/"Python.h").is_file()'; then
    echo 'Warning: install build-essential and python3.12-dev for torch.compile.' >&2
fi
mkdir -p input output work weights
pip_cmd=("$python" -m pip install --disable-pip-version-check)
torch_index="https://download.pytorch.org/whl/$cuda"
"${pip_cmd[@]}" --upgrade pip
"${pip_cmd[@]}" --index-url "$torch_index" "torch==2.14.0+$cuda" "torchvision==0.29.0+$cuda"
"${pip_cmd[@]}" numpy==2.3.5 opencv-python-headless==5.0.0.93 rfdetr==1.10.1 \
    safetensors==0.8.0 transformers==5.17.0 accelerate==1.15.0 einops==0.8.2 \
    scipy==1.18.1 colour-science==0.4.7 av==18.1.0 OpenImageIO==3.2.2.0 \
    'pillow>=11' 'tqdm>=4.66' 'cloudpickle>=3.1' psutil==7.2.2
# Upstream uses this combination for the video-only path. Letting pip resolve
# torchaudio's metadata would downgrade torch to 2.11 and break the CUDA kernels.
"${pip_cmd[@]}" --no-deps --index-url "$torch_index" "torchaudio==2.11.0+$cuda"
ltx_url="https://github.com/Lightricks/LTX-2/archive/f0f2f8607189c78a72420b2b63cb1975b5eca179.zip"
"${pip_cmd[@]}" --no-deps \
    "ltx-core @ ${ltx_url}#subdirectory=packages/ltx-core" \
    "ltx-pipelines @ ${ltx_url}#subdirectory=packages/ltx-pipelines"
"${pip_cmd[@]}" --no-deps --editable .
"$python" scripts/check_gpu.py
echo 'Ready. Accept Lightricks/LTX-2.5 access and run .venv/bin/hf auth login, then bash scripts/download-models.sh'
