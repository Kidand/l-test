
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import median

KEEP = 5
DEFAULTS = {"kiyo": (30.0, 0.04), "ltx": (90.0, 0.15), "ltx staged": (60.0, 0.4)}


def speeds_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "kukkiri" / "speeds.json"


def gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "none"


def staged(info: dict, cfg) -> bool:
    import torch

    from kukkiri.remaster import _above_1080p, _ltx_staged

    return bool(cfg.ltx and not cfg.full_frame and torch.cuda.is_available() and _ltx_staged(_above_1080p(info, cfg)))


def _key(model: str, staged: bool, gpu: str) -> str:
    return f"{model}|{'staged' if staged else 'one pass'}|{gpu}"


def _load() -> dict:
    try:
        return json.loads(speeds_path().read_text())
    except (OSError, ValueError):
        return {}


def record(model: str, staged: bool, gpu: str, setup_s: float, frame_s: float) -> None:
    speeds = _load()
    entry = speeds.setdefault(_key(model, staged, gpu), {"setup_s": [], "frame_s": []})
    entry["setup_s"] = [*entry["setup_s"], round(setup_s, 1)][-KEEP:]
    entry["frame_s"] = [*entry["frame_s"], round(frame_s, 5)][-KEEP:]
    speeds_path().parent.mkdir(parents=True, exist_ok=True)
    speeds_path().write_text(json.dumps(speeds, indent=1))


def estimate(model: str, staged: bool, gpu: str, frames: int) -> dict:
    entry = _load().get(_key(model, staged, gpu))
    if entry and entry.get("frame_s"):
        setup_s, frame_s = median(entry["setup_s"]), median(entry["frame_s"])
    else:
        setup_s, frame_s = DEFAULTS[("ltx staged" if staged else "ltx") if "ltx" in model else "kiyo"]
    return {"seconds": round(setup_s + frames * frame_s, 1), "measured": bool(entry and entry.get("frame_s"))}
