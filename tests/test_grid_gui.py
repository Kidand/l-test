"""Check Qt routing without launching a restoration or touching user settings."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from kukkiri import gui


class GridGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = gui.QApplication.instance() or gui.QApplication([])

    def test_grid_worker_arguments(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "KUKKIRI_GRID_DEFAULT": "1", "KUKKIRI_PORTABLE": tmp,
        }):
            win = gui.MainWindow()
            try:
                self.assertEqual(win.detector_mode.currentData(), "grid")
                self.assertFalse(win.sensitivity.isEnabled())
                win.model.setCurrentIndex(win.model.findData("kiyo-ltx-v1.2"))
                video = Path(tmp) / "sample.mp4"
                video.touch()
                win.add_files([str(video)])
                with patch.object(gui.QProcess, "start") as start:
                    win._next()
                    _, args = start.call_args.args
                    self.assertEqual(args[:4], ["-m", "kukkiri", "restore", str(video)])
                    self.assertEqual(args[args.index("--detector") + 1], "grid")
                    self.assertEqual(args[args.index("--model") + 1], "kiyo-ltx-v1.2")
                    self.assertNotIn("--full-frame", args)
                win.vr.setCurrentIndex(win.vr.findData("sbs"))
                self.assertEqual(win.detector_mode.currentData(), "auto")
                self.assertFalse(win.detector_mode.isEnabled())
                self.assertTrue(win.sensitivity.isEnabled())
            finally:
                win.proc = None
                win.current = None
                win.close()

    def test_worker_can_see_fork(self):
        worker = gui.QProcess()
        worker.start(os.environ.get("KUKKIRI_WORKER_PYTHON", sys.executable),
                     ["-m", "kukkiri", "restore", "--help"])
        self.assertTrue(worker.waitForFinished(30000))
        self.assertEqual(worker.exitCode(), 0)
        self.assertIn(b"--grid-log", bytes(worker.readAllStandardOutput()))


if __name__ == "__main__":
    unittest.main()
