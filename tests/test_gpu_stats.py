"""No CUDA initialization or real device access is needed."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import gpu_stats


class GPUStatsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"work"/"stats.json"

    def test_reordered_ids_uuid_mapping_and_missing_values(self):
        samples = [
            "0, GPU-eeee, 92, 60000, 448.4\n6, GPU-aaaa, 0, 481, N/A\n2, GPU-abbb, 13, 892, 89.6\n",
            "2, GPU-abbb, 23, 790, [Not Supported]\n6, GPU-aaaa, 30, 1570, 111\n",
        ]
        monitor = gpu_stats.GpuStats(["6", "GPU-abb", "0", "GPU-a", "MIG-xyz"], self.path, "render")
        with patch.object(gpu_stats.subprocess, "run",
                          side_effect=[subprocess.CompletedProcess([], 0, output) for output in samples]):
            monitor._sample()
            monitor._sample()
        monitor.bind(0, "AAAA")
        cards = monitor.summary()["cards"]
        self.assertEqual(set(cards), {"6","GPU-abb","0","GPU-a","MIG-xyz"})
        self.assertEqual(cards["6"]["util_avg_pct"], 15)
        self.assertEqual(cards["6"]["samples"], 2)
        self.assertEqual(cards["6"]["memory_peak_mib"], 1570)
        self.assertEqual(cards["6"]["power_avg_w"], 111)
        self.assertEqual(cards["0"], cards["6"])
        self.assertEqual(cards["GPU-abb"]["util_peak_pct"], 23)
        self.assertEqual(cards["GPU-abb"]["memory_peak_mib"], 892)
        self.assertEqual(cards["GPU-abb"]["power_avg_w"], 89.6)
        self.assertIsNone(cards["GPU-abb"]["power_w"])
        self.assertIsNone(cards["GPU-a"]["util_avg_pct"])
        self.assertIsNone(cards["MIG-xyz"]["util_pct"])

    def test_task_counters_and_per_kind(self):
        monitor = gpu_stats.GpuStats(["7","2"], self.path, "render")
        monitor.record("7", windows=2, batches=1, frames=192, batch_size=2, seconds=4, kind="ltx")
        monitor.record(7, windows=1, batches=1, frames=96, batch_size=1, seconds=3, kind="ltx")
        monitor.record(7, segments=1, seconds=1, kind="encode")
        cards = monitor.summary()["cards"]
        self.assertEqual(cards["7"]["tasks"], 3)
        self.assertEqual(cards["7"]["task_seconds"], 8)
        self.assertEqual(cards["7"]["max_task_seconds"], 4)
        self.assertEqual(cards["7"]["max_batch_size"], 2)
        self.assertEqual(cards["7"]["mean_batch_size"], 1.5)
        self.assertEqual(cards["7"]["by_kind"]["ltx"]["task_seconds"], 7)
        self.assertEqual(cards["7"]["by_kind"]["encode"]["segments"], 1)
        self.assertEqual(cards["7"]["frames_per_task_second"], 36)
        self.assertEqual(cards["2"]["frames"], 0)
        self.assertIsNone(cards["2"]["util_avg_pct"])
        report = gpu_stats.table(monitor.summary())
        self.assertIn("s/win", report)
        self.assertIn("2.3", report)

    def test_pipeline_profile_replaces_cumulative_values(self):
        monitor = gpu_stats.GpuStats(["0"], self.path, "render", report=False)
        monitor.profile("0", dict(h2d_bytes=1<<30, dit_s=5.0))
        monitor.profile(0, dict(h2d_bytes=2<<30, dit_s=7.0, d2h_s=.013))
        snapshot = monitor.summary()
        self.assertEqual(snapshot["cards"]["0"]["pipeline"]["dit_s"], 7.0)
        self.assertEqual(snapshot["cards"]["0"]["task_seconds"], 0)
        self.assertIn("VAE-out", gpu_stats.table(snapshot))
        self.assertIn("2.00", gpu_stats.table(snapshot))

    def test_span_excludes_warmup_and_tail_but_includes_idle_and_late_reports(self):
        with patch.object(gpu_stats.time, "monotonic", return_value=100) as clock:
            monitor = gpu_stats.GpuStats(["0", "1"], self.path, "render", report=False)
            # All reports, including the ordinal-to-UUID binding, arrive after sampling.
            for second, util in ((2,10), (4,100), (6,None), (7,0), (8,80), (12,5)):
                clock.return_value = 100+second
                with patch.object(gpu_stats, "_query", return_value={
                        "0": ("gpu-a", 15, 0, 0), "2": ("gpu-b", util, 0, 0)}):
                    monitor._sample()
            monitor.bind("0", "b")
            monitor.record("0", kind="ltx", started_at=107, seconds=1, windows=1, batches=1)
            monitor.record("0", kind="ltx", started_at=104, seconds=2, windows=1, batches=1)
            monitor.record("0", kind="prepare", seconds=3)
            monitor.record("0", kind="prepare_wait", seconds=0.25)
            monitor.record("0", kind="queue_wait", seconds=0.75)
            row = monitor.summary()["cards"]["0"]
            self.assertEqual(row["util_avg_pct"], 39)
            self.assertEqual(row["samples"], 5)
            self.assertEqual(row["active_samples"], 3)
            self.assertEqual(row["active_util_avg_pct"], 60)
            self.assertEqual(row["active_s"], 4)
            self.assertEqual(row["first_ltx_s"], 4)
            self.assertEqual(row["last_ltx_s"], 8)
            self.assertEqual(row["ltx_duty_pct"], 75)
            self.assertEqual(row["tail_s"], 4)
            self.assertEqual(row["prepare_wait_s"], .25)
            self.assertEqual(row["queue_wait_s"], .75)
            self.assertEqual(row["by_kind"]["queue_wait"]["task_seconds"], .75)
            self.assertEqual((row["tasks"], row["task_seconds"]), (3, 6))
            self.assertIn("Since(s)", gpu_stats.table(monitor.summary()))
            clock.return_value = 120
            monitor.__exit__(None, None, None)
            clock.return_value = 140
            final = monitor.summary()
            self.assertEqual(final["cards"]["0"]["tail_s"], 12)
            self.assertIsNone(final["cards"]["1"]["tail_s"])
            self.assertIn("Tail(s)", gpu_stats.table(final))
            self.assertEqual(json.loads(self.path.read_text()), final)

    def test_no_active_sample_and_single_batch(self):
        with patch.object(gpu_stats.time, "monotonic", return_value=100) as clock:
            monitor = gpu_stats.GpuStats(["7"], self.path, "render", report=False)
            with patch.object(gpu_stats, "_query", return_value={"7": ("gpu-a", 50, 0, 0)}):
                monitor._sample()
            clock.return_value = 106
            monitor.record("7", kind="ltx", started_at=105, seconds=.125)
            row = monitor.summary()["cards"]["7"]
            self.assertIsNone(row["active_util_avg_pct"])
            self.assertEqual(row["active_samples"], 0)
            self.assertEqual(row["ltx_duty_pct"], 100)
            self.assertEqual(row["tail_s"], .875)
            self.assertEqual(row["util_avg_pct"], 50)
            self.assertIn("Active%", gpu_stats.table(monitor.summary()))

    def test_legacy_table_without_active_fields(self):
        monitor = gpu_stats.GpuStats(["7"], self.path, "render", report=False)
        snapshot = monitor.summary()
        for key in ("active_s", "active_samples", "active_util_avg_pct", "ltx_duty_pct",
                    "queue_wait_s", "prepare_wait_s", "tail_s", "first_ltx_s", "last_ltx_s"):
            del snapshot["cards"]["7"][key]
        report = gpu_stats.table(snapshot)
        self.assertIn("s/win", report)
        self.assertNotIn("Active%", report)

    def test_missing_sampler_preserves_work_and_exception(self):
        err = io.StringIO()
        with patch.object(gpu_stats, "_query", side_effect=FileNotFoundError()), contextlib.redirect_stderr(err):
            with self.assertRaisesRegex(RuntimeError,"original failure"):
                with gpu_stats.GpuStats(["0"], self.path, "scan") as monitor:
                    monitor.record("0", segments=1, frames=900, seconds=2.5)
                    raise RuntimeError("original failure")
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved["state"],"interrupted")
        self.assertEqual(saved["sampling_errors"],1)
        self.assertEqual(saved["cards"]["0"]["segments"],1)
        self.assertEqual(saved["cards"]["0"]["frames"],900)
        self.assertIn("N/A",err.getvalue())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_slow_sampler_does_not_block_dispatch_or_replace_final(self):
        started, release = threading.Event(), threading.Event()
        def delayed():
            started.set()
            release.wait(timeout=5)
            return {"0": ("gpu-aaa", 45.0, 500.0, 300.0)}

        try:
            with patch.object(gpu_stats,"_query",side_effect=delayed):
                with gpu_stats.GpuStats(["0"],self.path,"scan",report=False) as monitor:
                    self.assertTrue(started.wait(timeout=2))
                    monitor.record("0",seconds=0.25,segments=1)
            self.assertTrue(monitor._thread.is_alive())
            saved = self.path.read_bytes()
            self.assertEqual(json.loads(saved)["state"], "complete")
        finally:
            release.set()
            monitor._thread.join(timeout=1)
        self.assertEqual(self.path.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
