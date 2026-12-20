"""CPU end-to-end parity: replace only the model and CUDA API with deterministic fakes."""
import base64
import json
import signal
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
import h100
from kukkiri.detector import Detection
from kukkiri.tracker import FACE_LABEL
from gpu_stats import GpuStats
from long_scan import atomic, read_masks, workload
from window_pool import schedule, gpu_loop


class FakeModel:
    def __init__(self, *args, **kwargs):
        pass

    def warm(self, count):
        pass

    canvas = 512

    @staticmethod
    def one(crops, lead):
        result = np.bitwise_xor(crops, 23)
        if lead is not None:
            result[:len(lead)] = lead
        return result

    def restore_batch(self, crops, leads):
        assert len(crops) == 2
        return [self.one(x,y) for x,y in zip(crops,leads)]

    def restore_clip(self, track, indices, canvas, lead=None):
        return self.one(canvas.crops.numpy(), None if lead is None else lead.numpy())


def simulated_gpu(*args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    with patch.dict(sys.modules, {"kukkiri.ltx":SimpleNamespace(LtxRestorer=FakeModel)}), \
            patch.object(torch.cuda,"device_count",return_value=1), \
            patch.object(torch.cuda,"set_device"), patch.object(torch.cuda,"synchronize"), \
            patch.object(torch.cuda,"get_device_properties",return_value=SimpleNamespace(uuid=None)):
        gpu_loop(*args)


def video_hash(path):
    return subprocess.check_output(["ffmpeg","-v","error","-xerror","-i",str(path),"-map","0:v:0",
                                    "-f","hash","-hash","sha256","-"])


class WindowRenderTest(unittest.TestCase):
    def test_two_classes_two_tracks_recheck_and_resume(self):
        """Keep real decoding, fusion, LTX window workers, blending, muxing and output scan."""
        import window_pool

        class SyntheticRF:
            model = SimpleNamespace(model=SimpleNamespace(resolution=60))
            views = 0

            def detect_frames(self, batch, batch_size):
                result = []
                for image in batch:
                    index = self.views % 5
                    self.views += 1
                    if index not in (0, 4):
                        result.append([])
                        continue
                    # One region is only visible in the last tile.
                    x = 5 if index == 0 else 30
                    mask = np.zeros(image.shape[:2], bool)
                    mask[15:32, x:x+14] = True
                    result.append([Detection((x,15,x+14,32), .99, FACE_LABEL if index else 0, mask)])
                return result

        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0",
                KUKKIRI_DEVICE="cpu", KUKKIRI_RF_BATCH="7", LTEST_PROGRESS="off"):
            root = Path(name)
            src = root/"source.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=size=192x128:rate=12",
                            "-frames:v","24","-c:v","libx264","-g","12",str(src)], check=True)
            args = SimpleNamespace(action="run", input=src, job_name="fresh", seconds=1, gpus=1,
                                   scheduler="auto", batch_size=2, encoders=1, window_cache_gib=1,
                                   detector="rf", rf_tiles=True, recheck=True, precision="bf16",
                                   ltx_min_size=0, compile=False, crf=16, part_mb=100)
            work = root/"work"/"fresh"
            jobs = []
            def dispatch(tasks, fn, opts, folder, record, tick, ids, stats, phase):
                self.assertIn(phase, ("scan", "recheck"))
                for i, task in enumerate(tasks):
                    jobs.append((phase, task[3]))
                    h100.worker.index = i
                    record(fn(task))
                    tick({}, True)
                    if len(jobs) == 3:
                        raise InterruptedError("pause after one review segment")

            fake = SimpleNamespace(net=SyntheticRF(), settings=vars(args), counters={})
            self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
            with patch.object(h100, "ROOT", root), patch.object(h100, "worker", fake, create=True), \
                    patch.object(h100, "preflight"), patch.object(h100, "_dispatch_segments", dispatch), \
                    patch.object(window_pool, "schedule", lambda *a: schedule(*a, loop=simulated_gpu)):
                with self.assertRaises(InterruptedError):
                    h100.run(args)
                self.assertTrue((root/"output"/"fresh-parts"/"manifest.json").exists())
                self.assertFalse((work/"residuals.json").exists())
                self.assertFalse(list((work/"scan").glob("*.masks")))
                h100.run(args)
                self.assertEqual(jobs, [("scan", 0), ("scan", 12), ("recheck", 0), ("recheck", 12)])
                self.assertEqual(fake.net.views, (24 + 24 + 1)*5)
                plan = h100.load(work/"plan.json")["totals"]
                self.assertEqual((plan["ltx"], plan["multi_region_frames"], plan["ltx_regions"]), (24,24,48))
                counts = h100.load(work/"regions.json")["totals"]
                self.assertEqual((counts["planned_regions"], counts["blended_regions"]), (48,48))
                self.assertEqual(h100.load(work/"residuals.json")["totals"]["region_hits"], 48)
                self.assertEqual(h100.load(work/"status.json")["phase"], "complete")
                args.rf_tiles = False
                with self.assertRaisesRegex(ValueError, "--job-name"):
                    h100.run(args)

    def test_native_and_replayed_segments_match(self):
        os.environ.update(CUDA_VISIBLE_DEVICES="",KUKKIRI_DEVICE="cpu",LTEST_CRF="16")
        from kukkiri.remaster import RemasterConfig, _remaster_once
        with tempfile.TemporaryDirectory() as name:
            work=Path(name)
            for child in ("scan","parts","done","tmp"):
                (work/child).mkdir()
            src=work/"source.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=192x128:rate=24",
                            "-frames:v","194","-c:v","libx264","-pix_fmt","yuv420p","-g","48",str(src)],check=True)
            meta=dict(h100.probe(src),min_side=0)
            tasks=[]
            for offset in (0,97):
                records=[]
                for i in range(97):
                    x=25+i//5
                    mask=np.zeros((128,192),dtype=np.uint8)
                    mask[31:88,x:x+60]=1
                    value=base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode()
                    records.append([False,[[[x,31,x+60,88],0.99,value]]])
                row=dict(start=offset,end=offset+97,**workload(records,meta))
                self.assertEqual(row["windows"],2)
                atomic(work/"scan"/f"{offset:09d}.masks",zlib.compress(json.dumps(records).encode()))
                tasks.append((src,meta,work,row))

            reference=work/"serial.hevc"
            detector=SimpleNamespace(replay=read_masks(work/"scan",tasks[0][-1],meta),trt=False)
            restorer=SimpleNamespace(device="cpu",warm=lambda _:None,ltx=FakeModel(),ltx_min_size=0)
            _remaster_once(src,reference,work,config=RemasterConfig(ltx=True,version="ltx-v1.2",
                ltx_min_size=0,max_fps=0,codec="hevc",batch=1),part=True,frame_range=(0,97),
                input_matrix=meta["matrix"],cached_models=(detector,restorer),scratch=work/"tmp")
            opts=dict(batch_size=2,encoders=1,window_cache_gib=1,precision="bf16",crf=16,
                      compile=False,detector="rf",gpus=1)
            receipts=[]
            with GpuStats(["-1"],work/"stats.json","render",report=False) as stats:
                schedule(tasks,opts,work,receipts.append,lambda *_:None,["-1"],stats,loop=simulated_gpu)
            self.assertEqual(sum(r["restored"] for r in receipts),194)
            self.assertEqual(stats.summary()["cards"]["-1"]["batches"],2)
            self.assertEqual(video_hash(reference),video_hash(work/"parts/000000000.hevc"))
            self.assertFalse(list((work/"windows").iterdir()))


if __name__=="__main__":
    unittest.main()
