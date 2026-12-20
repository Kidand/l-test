"""Progress rendering for CLI callers. Reserve stdout for machine-readable summaries."""
from __future__ import annotations

import os
import sys

from tqdm import tqdm


def progress_enabled() -> bool:
    mode = os.getenv("LTEST_PROGRESS", "auto").strip().lower()
    if mode in ("on", "off"):
        return mode == "on"
    return bool(sys.stderr and sys.stderr.isatty())


def progress(desc, total, *, initial=0, unit="frame", unit_scale=False, enabled=None):
    if enabled is None:
        enabled = progress_enabled()
    return tqdm(desc=desc, total=total, initial=initial, unit=unit, unit_scale=unit_scale,
                dynamic_ncols=True, mininterval=0.4, miniters=1, file=sys.stderr,
                disable=not enabled, leave=True)
