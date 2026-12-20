"""Checks for multi-worker progress accounting without CUDA or input media."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"bin"), str(ROOT)]
import h100
from progress_ui import progress_enabled


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.out, self.err = io.StringIO(), io.StringIO()
        self.enterContext(patch.object(sys, "stdout", self.out))
        self.enterContext(patch.object(sys, "stderr", self.err))
        self.enterContext(patch.dict(os.environ, LTEST_PROGRESS="auto"))

    def test_auto_detect(self):
        self.assertFalse(progress_enabled())
        with patch.object(self.err, "isatty", return_value=True):
            self.assertTrue(progress_enabled())
            with patch.dict(os.environ, LTEST_PROGRESS="off"):
                self.assertFalse(progress_enabled())

    def test_resume_and_out_of_order(self):
        status = self.work/"status.json"
        done = [{"frames":60,"restored":17}]
        tasks = [(None,None,None,{"frames":60}),(None,None,None,{"frames":12})]
        def simulate(tasks, fn, opts, work, record, tick):
            self.assertEqual(h100.load(status)["frames_done"], 60)
            # The short tail finishes first, while another segment is in flight.
            record({"frames":12,"restored":0})
            tick({0:15}, True)
            self.assertEqual(h100.load(status)["frames_done"],87)
            tick({0:60}, True)
            self.assertEqual(h100.load(status)["frames_done"],131)
            record({"frames":60,"restored":38})
            tick({}, True)
        with patch.object(h100, "dispatch", side_effect=simulate):
            h100.track_phase("render",self.work,{"frames":132},{},tasks,None,done)
        data = h100.load(status)
        self.assertEqual((data["frames_done"],data["restored"],data["eta_s"]), (132,55,0))
        self.assertEqual(self.err.getvalue(), "")
        self.assertEqual([json.loads(s)["completed"] for s in self.out.getvalue().splitlines()],
                         [1,2,2,3])

    def test_watch_stops_and_reads_legacy_segments(self):
        with patch.dict(os.environ,LTEST_PROGRESS="on"):
            h100.save(self.work/"status.json",dict(phase="render",completed=2,segments=5))
            h100.watch(self.work)
            self.assertIn("2/5", self.err.getvalue())
            h100.save(self.work/"status.json",dict(phase="scan",completed=2,segments=5,
                      frames_done=88,total_frames=200,eta_s=12,fps=9.3))
            h100.watch(self.work)
            self.assertIn("88/200", self.err.getvalue())
            self.assertIn("00:12", self.err.getvalue())

    def test_fast_transition_finishes_bar_but_pause_does_not(self):
        with patch.dict(os.environ, LTEST_PROGRESS="on"):
            status = self.work/"status.json"
            h100.save(status,dict(phase="scan",completed=0,segments=24,frames_done=0,total_frames=720))
            h100.watch(self.work)
            self.assertNotIn("100%",self.err.getvalue())
            def finish(_):
                h100.save(status,dict(phase="scanned",completed=24,segments=24,frames=720))
            with patch.object(h100,"running",side_effect=[True,False]), patch.object(h100.time,"sleep",finish):
                h100.watch(self.work)
            self.assertIn("720/720",self.err.getvalue())

    def test_cached_scan_and_failed_worker(self):
        with patch.dict(os.environ,LTEST_PROGRESS="on"):
            cached = dict(h100.totals([]), frames=120, ltx=37, detected=37, restore=37,
                          ltx_with_overlap=37, windows=1)
            h100.track_phase("scan",self.work,{"frames":120},{},[],None,[cached])
            self.assertIn("100%",self.err.getvalue())
            self.assertIn("ltx=37",self.err.getvalue())
            with patch.object(h100,"dispatch",side_effect=RuntimeError("worker error")):
                with self.assertRaisesRegex(RuntimeError,"worker error"):
                    h100.track_phase("scan",self.work,{"frames":120},{},[(0,0,0,0,120)],None,[])
            self.assertEqual(h100.load(self.work/"status.json")["completed"],0)


if __name__=="__main__":
    unittest.main()
