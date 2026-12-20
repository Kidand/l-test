"""Allow running the standalone bin scripts from a checkout without pip install."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kukkiri.progress_ui import progress, progress_enabled

__all__ = ["progress", "progress_enabled"]
