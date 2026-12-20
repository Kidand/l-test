
import os
import sys
from pathlib import Path

DATA = "data"


def setup(app: Path | None = None) -> Path | None:
    data = Path(app or Path(sys.executable).resolve().parent) / DATA
    if not data.is_dir():
        return None
    folders = {"LOCALAPPDATA": "local", "APPDATA": "roaming", "PROGRAMDATA": "programdata", "TEMP": "temp", "TMP": "temp",
               "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda"}
    for var, sub in folders.items():
        (data / sub).mkdir(exist_ok=True)
        os.environ[var] = str(data / sub)
    os.environ["KUKKIRI_PORTABLE"] = str(data)
    import tempfile

    tempfile.tempdir = str(data / "temp")
    return data


def settings_file() -> Path | None:
    data = os.environ.get("KUKKIRI_PORTABLE")
    return Path(data) / "kukkiri.ini" if data else None
