"""Job-private, optional fast storage for window workers and CPU encoders."""
from __future__ import annotations

from contextlib import ExitStack, suppress
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _remove_empty(path):
    # A paused job retains verified windows. Never recursively clear the base.
    with suppress(OSError):
        path.rmdir()


class WindowScratch:
    """Hold a verified read-only source copy for the lifetime of the worker pool.

    The caller holds the job lock, creates individual segment directories and
    releases each only after its encoded receipt is durable.
    """

    def __init__(self, src, meta, work, opts):
        self.source = Path(src)
        self.work = Path(work)
        self.legacy = self.work / "windows"
        self.meta, self.opts = meta, opts
        self.root = None
        self._stack = ExitStack()

    def __enter__(self):
        if self.legacy.is_symlink():
            raise ValueError("Refusing a linked window cache")
        self.legacy.mkdir(mode=0o700, exist_ok=True)
        location = self.opts.get("window_cache_dir")
        if not location:
            return self
        base = Path(location)
        if not base.is_absolute():
            raise ValueError("--window-cache-dir must be an absolute directory")
        base.mkdir(parents=True, mode=0o700, exist_ok=True)
        digest = self.meta.get("sha256") or _sha(self.source)
        render = self.work / "render.json"
        settings = json.loads(render.read_text()) if render.is_file() else {
            k: self.opts.get(k) for k in ("model", "precision", "compile", "crf")}
        identity = json.dumps([os.geteuid(), str(self.work.resolve()), self.work.stat().st_ino,
                               digest, self.meta, settings], sort_keys=True).encode()
        name = "l-test-" + hashlib.sha256(identity).hexdigest()[:32]
        root = base.resolve() / name
        root.mkdir(mode=0o700, exist_ok=True)
        info = root.lstat()
        # Kubernetes tmpfs volumes often inherit setgid. On a directory
        # this controls group inheritance and grants no group access.
        if not (stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
                and stat.S_IMODE(info.st_mode) in (0o700, 0o700 | stat.S_ISGID)):
            raise ValueError("Refusing an unsafe window cache. Choose a private --window-cache-dir.")
        self.root = root
        # __exit__ does not run when acquisition itself fails.
        with ExitStack() as stack:
            stack.callback(_remove_empty, root)
            available = shutil.disk_usage(root).free
            required = self.source.stat().st_size + (self.opts["window_cache_gib"] << 30)
            if available < required:
                raise RuntimeError(f"Window scratch needs {required/2**30:.2f} GiB with input, "
                                   f"only {available/2**30:.2f} GiB free. Reduce --window-cache-gib "
                                   "or choose another --window-cache-dir.")
            with tempfile.NamedTemporaryFile(dir=root, suffix=".mp4", delete=False) as f:
                staged = Path(f.name)
            stack.callback(staged.unlink, missing_ok=True)
            shutil.copyfile(self.source, staged)
            if _sha(staged) != digest:
                raise RuntimeError("Staged video failed source SHA-256 verification")
            staged.chmod(0o400)
            self.source = staged
            self._stack = stack.pop_all()
        return self

    def directory(self, segment: int) -> Path:
        # Old checkpoints stay in place through migration. A second copy of
        # potentially hundreds of GiB is unnecessary.
        name = f"{segment:09d}"
        path = self.legacy / name
        if self.root is not None and not os.path.lexists(path):
            # Re-scanning can assign the same track/start to different pixels.
            masks = self.work / "scan" / (name + ".masks")
            path = self.root / f"{name}-{_sha(masks)}"
        if path.is_symlink():
            raise ValueError("Refusing a linked segment cache")
        # The scheduler removes a completed directory. Do not claim arbitrary
        # files or follow links when reopening an existing checkpoint.
        if path.exists():
            with os.scandir(path) as entries:
                for entry in entries:
                    if not (re.fullmatch(r"[0-9]+-[0-9]+\.(npy|partial|sha256(\.new)?)", entry.name)
                            and entry.is_file(follow_symlinks=False)):
                        raise ValueError("Unexpected entry in segment cache")
        return path

    def __exit__(self, *args):
        self._stack.close()
