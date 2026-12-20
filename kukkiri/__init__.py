
import os

if not (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF")):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.7"


def _rocm_torch() -> bool:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return "rocm" in version("torch")
    except PackageNotFoundError:
        return False


if "expandable_segments" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") + os.environ.get("PYTORCH_ALLOC_CONF", "") \
        and _rocm_torch():
    import warnings

    warnings.warn("expandable_segments in PYTORCH_CUDA_ALLOC_CONF corrupts kiyo-ltx's output on AMD GPUs (ROCm): "
                  "use garbage_collection_threshold:0.7 instead")
if os.name == "nt" and "MIOPEN_DISABLE_CACHE" not in os.environ and _rocm_torch():
    os.environ["MIOPEN_DISABLE_CACHE"] = "1"

__version__ = "0.1.3"
