"""Synthetic files only. No CUDA, detector weights or input footage."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from window_scratch import WindowScratch


class ScratchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name) / "job"
        self.base = Path(tmp.name) / "fast"
        (self.work / "scan").mkdir(parents=True)
        self.masks = self.work / "scan" / "000000000.masks"
        self.masks.write_bytes(b"first synthetic scan")
        self.src = self.work / "input.mp4"
        self.src.write_bytes(bytes(range(100)))
        self.meta = {"sha256": hashlib.sha256(self.src.read_bytes()).hexdigest()}
        self.opts = dict(window_cache_dir=self.base, window_cache_gib=1)
        self.disk = self.enterContext(patch("window_scratch.shutil.disk_usage",
                                            return_value=SimpleNamespace(free=2 << 30)))

    def scratch(self):
        return WindowScratch(self.src, self.meta, self.work, self.opts)

    def test_default_is_in_place(self):
        with WindowScratch(self.src, self.meta, self.work, {}) as scratch:
            self.assertEqual(scratch.source, self.src)
            self.assertEqual(scratch.directory(0), self.work / "windows" / "000000000")
        self.assertTrue(self.src.exists())
        self.disk.assert_not_called()

    def test_setgid_inheritance_does_not_authorize_group_access(self):
        with self.scratch() as scratch:
            root = scratch.root
            scratch.directory(0).mkdir()
        root.chmod(0o2700)
        with self.scratch() as scratch:
            self.assertEqual(scratch.root, root)
            self.assertEqual(root.stat().st_mode & 0o077, 0)
        root.chmod(0o2750)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            with self.scratch():
                self.fail()

    def test_resume_and_legacy_precedence(self):
        with self.assertRaises(SystemExit), self.scratch() as scratch:
            staged, directory = scratch.source, scratch.directory(0)
            self.assertEqual(staged.read_bytes(), self.src.read_bytes())
            self.assertEqual(staged.parent, directory.parent)
            self.assertEqual(staged.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual(staged.stat().st_mode & 0o777, 0o400)
            directory.mkdir()
            checkpoint = directory / "2-84.npy"
            checkpoint.write_bytes(b"pending")
            raise SystemExit()
        self.assertFalse(staged.exists())
        self.assertEqual(checkpoint.read_bytes(), b"pending")
        with self.scratch() as scratch:
            self.assertEqual(scratch.directory(0), directory)
            self.masks.write_bytes(b"different mask")
            self.assertNotEqual(scratch.directory(0), directory)
            legacy = self.work / "windows" / "000000000"
            legacy.mkdir()
            (legacy / "2-84.npy").write_bytes(b"legacy")
            self.assertEqual(scratch.directory(0), legacy)
        self.assertEqual(self.src.read_bytes(), bytes(range(100)))
        self.assertTrue(checkpoint.exists())

    def test_settings_and_job_isolation(self):
        with self.scratch() as scratch:
            original = scratch.directory(0)
        self.assertFalse(original.parent.exists())
        with self.scratch() as scratch:
            self.assertEqual(scratch.directory(0), original)
        self.opts["precision"] = "int8"
        with self.scratch() as scratch:
            self.assertNotEqual(scratch.directory(0), original)
        self.opts.pop("precision")
        self.work = self.work.parent / "another"
        (self.work / "scan").mkdir(parents=True)
        (self.work / "scan" / self.masks.name).write_bytes(self.masks.read_bytes())
        with self.scratch() as scratch:
            self.assertNotEqual(scratch.directory(0), original)

    def test_failed_stage_and_space_check(self):
        self.disk.return_value.free = 1 << 30  # no room for the additional input
        with self.assertRaisesRegex(RuntimeError, "GiB"), self.scratch():
            self.fail()
        self.disk.return_value.free = 2 << 30
        self.meta["sha256"] = "0"*64
        with self.assertRaisesRegex(RuntimeError, "SHA-256"), self.scratch():
            self.fail()
        self.assertTrue(self.src.exists())
        self.assertEqual(list(self.base.iterdir()), [])

    def test_refuse_unsafe_paths_and_unrelated_files(self):
        self.opts["window_cache_dir"] = Path("relative")
        with self.assertRaisesRegex(ValueError, "absolute"), self.scratch():
            self.fail()
        self.opts["window_cache_dir"] = self.base
        with self.scratch() as scratch:
            directory = scratch.directory(0)
            directory.mkdir()
            unrelated = directory / "keep"
            unrelated.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                scratch.directory(0)
            (self.work / "windows" / "000000000").symlink_to(directory)
            with self.assertRaisesRegex(ValueError, "linked"):
                scratch.directory(0)
        self.assertEqual(unrelated.read_bytes(), b"unrelated")
        directory.parent.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "unsafe"), self.scratch():
            self.fail()
        self.assertEqual(unrelated.read_bytes(), b"unrelated")


if __name__ == "__main__":
    unittest.main()
