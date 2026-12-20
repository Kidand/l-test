"""Exercise dynamic scheduling with synthetic descriptors and no real GPU or weights."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"bin"),str(ROOT)]
from gpu_stats import GpuStats
from long_scan import atomic, pack, save, workload
from window_plan import Window
from window_pool import Ready, Task, infer, save_window, schedule, valid_window


def fake_card(gpu,src,meta,opts,inbox,events,stop):
    while not stop.is_set():
        batch = inbox.get()
        if batch is None:
            return
        assert len({t.bucket for t in batch}) == 1
        for task in batch:
            if task.previous:
                assert task.path(task.previous).exists()
            save_window(task, np.full((task.window.length,512,512,3),task.segment%256,np.uint8))
        events.put(("done",gpu,(0.1,[len(batch)],opts["batch_size"],0.01,0.01)))


def fake_encoder(index,task,paths):
    row = task[-1]
    assert len(paths) == row["windows"]
    for path in paths.values():
        assert np.load(path,mmap_mode="r",allow_pickle=False)[0,0,0,0] == row["start"]%256
    return row


def tiny_jobs(work, count):
    meta = dict(height=128,width=128,min_side=0,frames=2*count,fps=30)
    rng = np.random.default_rng(29)
    image = rng.integers(0,256,(8,8),dtype=np.uint8).repeat(16,0).repeat(16,1)
    rows = [[False,pack(image)]]*2
    plan = workload(rows,meta)
    assert plan["windows"] == 1
    tasks = []
    (work/"scan").mkdir()
    for i in range(count):
        start = 2*i
        atomic(work/"scan"/f"{start:09d}.masks",zlib.compress(json.dumps(rows).encode()))
        tasks.append((work/"unused",meta,work,dict(plan,start=start,end=start+2)))
    return tasks


class PoolTests(unittest.TestCase):
    def test_finish_early_segment_before_later_long_windows(self):
        with tempfile.TemporaryDirectory() as name:
            ready = Ready()
            for index in range(5):
                w = Window(0, 0, 8 if not index else 95, (0,0,32,32))
                ready.chain(index, [w], Path(name)/str(index))
            # Once the older pair can be retired, it must not wait for the
            # entire queue of longer windows to drain.
            taken = ready.take(2, gpu="0")
            self.assertIn(0, [task.segment for task in taken + ready.take(2,gpu="1")])

    def test_cpu_sizing_and_manual_override(self):
        import h100
        with patch.object(h100, "cpu_budget", return_value=184):
            opts = dict(gpus=8, x265_pools=4, replay_threads=2)
            h100.tune_workers(opts)
            self.assertEqual((opts["input_workers"],opts["encoders"]), (2,15))
        with patch.object(h100, "cpu_budget", return_value=8):
            opts = dict(gpus=8, encoders=0, input_workers=0)
            h100.tune_workers(opts)
            self.assertEqual((opts["input_workers"],opts["encoders"]), (1,1))
            opts.update(encoders=3, input_workers=2)
            h100.tune_workers(opts)
            self.assertEqual((opts["input_workers"],opts["encoders"]), (2,3))

    def test_dependencies_and_shapes(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            ready = Ready()
            for segment in (0, 900, 1800):
                w=Window(0,0,95,(0,0,32,32))
                child=Window(0,84,179,w.rect,w.key)
                ready.chain(segment,[w,child],directory/str(segment))
            first = ready.take(4, reserve=1)
            self.assertEqual(len(first),2)
            ready.finish(first[0])
            self.assertEqual(ready.count,2)
            self.assertEqual(len(ready.take(4)),1)  # first and continuation cannot mix
            self.assertEqual(ready.take(4)[0].previous,w)
            self.assertEqual(len(ready.next),2)

    def test_oom_splits_only_batch_and_preserves_order(self):
        class Model:
            def restore_batch(self,x,leads):
                if len(x)>2:
                    raise MemoryError
                return [a+b for a,b in zip(x,leads)]
        result,sizes,limit=infer(Model(),[(i,i*2) for i in range(5)],4,MemoryError,lambda:None)
        self.assertEqual((result,sizes,limit),([0,3,6,9,12],[2,2,1],2))
        class Broken:
            def restore_batch(self,*args):
                raise MemoryError("no room for one")
        with self.assertRaises(MemoryError):
            infer(Broken(),[(1,None)],1,MemoryError,lambda:None)

    def test_cache_corruption_and_pause(self):
        with tempfile.TemporaryDirectory() as name:
            work=Path(name)
            tasks=tiny_jobs(work,1)
            w=Window(0,0,1,(0,0,128,128))
            directory=work/"windows"/"000000000"
            directory.mkdir(parents=True)
            task=Task(0,w,None,directory)
            data=np.zeros((2,512,512,3),dtype=np.uint8)
            save_window(task,data)
            self.assertTrue(valid_window(task))
            with task.output.open("r+b") as f:
                f.seek(-1,os.SEEK_END)
                f.write(b"\x01")
            self.assertFalse(valid_window(task))
            save_window(task,data)
            (work/"pause").touch()
            with GpuStats(["0"],work/"stats.json","test",report=False) as stats:
                opts=dict(crf=16,batch_size=2,encoders=1,window_cache_gib=1)
                with self.assertRaises(SystemExit):
                    schedule(tasks,opts,work,None,None,["0"],stats,loop=fake_card,encoder=fake_encoder)
                (work/"pause").unlink()
                done=[]
                schedule(tasks,opts,work,done.append,lambda *_:None,["0"],stats,
                         loop=fake_card,encoder=fake_encoder)
                self.assertEqual(len(done),1)
                self.assertEqual(stats.summary()["cards"]["0"]["windows"],0)

    def test_eight_cards_out_of_order_and_cleanup(self):
        with tempfile.TemporaryDirectory() as name:
            work=Path(name)
            tasks=tiny_jobs(work,37)
            opts=dict(crf=16,batch_size=2,encoders=2,window_cache_gib=1)
            ids=list(map(str,range(8)))
            done,progress=[],[]
            with GpuStats(ids,work/"stats.json","test",report=False) as stats:
                schedule(tasks,opts,work,done.append,lambda *args: progress.append(args[2]),
                         ids,stats,loop=fake_card,encoder=fake_encoder)
            self.assertEqual(sorted(r["start"] for r in done),list(range(0,74,2)))
            cards=stats.summary()["cards"]
            self.assertEqual(sum(c["windows"] for c in cards.values()),37)
            self.assertTrue(all(c["max_batch_size"]==2 for c in cards.values()))
            self.assertFalse(list((work/"windows").iterdir()))
            self.assertEqual(progress[-1]["windows_done"],37)


if __name__=="__main__":
    unittest.main()
