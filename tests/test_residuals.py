"""Post-render reports from synthetic detections only."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
from kukkiri.detector import Detection
from residuals import analyze, write_report


def box(x=5, score=.8):
    mask = np.zeros((48, 96), bool)
    mask[10:30, x:x + 20] = True
    return Detection((x, 10, x + 20, 30), np.float32(score), label=0, mask=mask)


class ResidualTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.meta = dict(fps=30, frames=4, height=48, width=96)

    def report(self, rows):
        totals = write_report(rows, self.meta, self.folder)
        report = json.loads((self.folder / "residuals.json").read_text())
        with (self.folder / "residuals.csv").open(newline="") as f:
            csv_rows = list(csv.DictReader(f))
        self.assertEqual(len(csv_rows), totals["interval_count"])
        self.assertEqual(report["totals"], totals)
        return report, csv_rows

    def test_no_detections(self):
        report, rows = self.report([analyze([(False, [])] * 4, self.meta, 0)])
        self.assertEqual(rows, [])
        self.assertEqual(report["tracks"], [])
        self.assertEqual(report["totals"]["frames"], 4)
        self.assertEqual(report["totals"]["residual_frames"], 0)
        self.assertEqual(report["totals"]["max_regions"], 0)

    def test_two_regions_and_duplicate(self):
        records = [(False, [box(), box(), box(55, .95)]), (False, [box(), box(55, .75)]),
                   (False, [box()]), (False, [])]
        row = analyze(records, self.meta, 0)
        report, rows = self.report([json.loads(json.dumps(row))])
        self.assertEqual(row["track_count"], 2)
        self.assertEqual(row["residual_frames"], 3)
        self.assertEqual(row["region_hits"], 5)
        self.assertEqual(row["multi_region_frames"], 2)
        self.assertEqual(row["max_regions"], 2)
        self.assertEqual(report["tracks"][1]["mean_score"], .85)
        self.assertEqual(rows[0]["peak_score"], "0.95")
        self.assertEqual(rows[0]["end_time"], "00:00:00.100")
        for key in ("box", "mask", "label", "path"):
            self.assertNotIn(key, json.dumps(report))

    def test_gap_does_not_inflate_observations(self):
        records = [(False, [box()]), (False, []), (False, [box()]), (False, [box()])]
        row = analyze(records, self.meta, 5220)
        self.assertEqual(row["track_count"], 1)
        self.assertEqual(row["tracks"][0]["gap_frames"], 1)
        self.assertEqual(row["tracks"][0]["observed_frames"], 3)
        self.assertEqual(row["continuous_frames"], 2)
        self.assertEqual(row["isolated_frames"], 1)
        self.assertEqual(row["intervals"][0]["start_time"], "00:02:54.000")
        self.assertEqual([(i["start"], i["end"]) for i in row["intervals"]],
                         [(5220, 5221), (5222, 5224)])

    def test_unordered_boundary_merge_and_cuts(self):
        hit = (False, [box(score=.4)])
        cut = (True, [box(55)])
        first = analyze([hit, cut], self.meta, 0)
        last = analyze([hit, cut], self.meta, 2)
        self.assertEqual(first["isolated_frames"], 2)
        report, rows = self.report([last, first])
        self.assertEqual([i["kind"] for i in rows], ["isolated", "continuous", "isolated"])
        self.assertEqual(report["totals"]["track_count"], 4)
        self.assertEqual(report["totals"]["isolated_frames"], 2)
        self.assertEqual(report["totals"]["continuous_frames"], 2)
        self.assertEqual(report["intervals"][1]["region_hits"], 2)
        self.assertEqual(report["intervals"][1]["peak_score"], .8)
        self.assertEqual(first["intervals"][1]["end"], 2)  # No mutation on resume.
        report, rows = self.report([first, analyze([cut, cut], self.meta, 2)])
        self.assertEqual(report["totals"]["isolated_frames"], 4)
        self.assertEqual(len(rows), 4)

    def test_partial_duplicate_and_missing_segments(self):
        a = analyze([(False, [])] * 2, self.meta, 0)
        b = analyze([(False, [])], self.meta, 3)
        for rows in ([a], [a, a], [a, b]):
            with self.assertRaises(ValueError):
                write_report(rows, self.meta, self.folder)
        self.assertEqual(list(self.folder.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
