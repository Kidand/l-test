"""No user files or network. Test the real FFmpeg and multiprocessing paths on generated frames."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]
import h100 as runner
from split_downloads import split_downloads


class ServerTests(unittest.TestCase):
    def test_worker_binding(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"):
            with self.assertRaises(ValueError):
                runner.dispatch([1], str, {"gpus":3}, Path(tmp), print)

    def test_assembly_and_resume(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"):
            root=Path(temp)
            src=root/"synthetic.mp4"
            cmd=["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=320x192:rate=24:duration=6",
                 "-f","lavfi","-i","sine=frequency=500:sample_rate=48000:duration=6",
                 "-map","0:v:0","-map","1:a:0","-c:v","libx264","-g","24","-pix_fmt","yuv420p",
                 "-c:a","aac",str(src)]
            subprocess.run(cmd,check=True)
            work=root/"work"
            for name in ("done","parts","scan","tmp"):
                (work/name).mkdir(parents=True)
            meta=dict(runner.probe(src),seconds=1,detector="grid")
            opts=dict(precision="bf16",compile=False,crf=16,gpus=2,detector="grid")
            rows=runner.scan(src,work,meta,opts)
            self.assertEqual(6,len(rows))
            self.assertEqual(144,sum(row["frames"] for row in rows))
            # Exercise the codec, checkpoint, reset and mux paths without invoking a GPU.
            for row in rows:
                row.update(restore=0,ltx=0,ltx_with_overlap=0)
            target=root/"complete.mp4"
            runner.render(src,work,meta,opts,rows,target)
            self.assertTrue(target.exists())
            self.assertFalse(list((work/"tmp").iterdir()))
            self.assertFalse(list((work/"scan").glob("*.masks")))
            second=root/"again.mp4"
            with patch.object(runner, "dispatch", side_effect=lambda tasks,*_: self.assertFalse(tasks)):
                runner.render(src,work,meta,opts,rows,second)
            self.assertEqual(runner.sha(target),runner.sha(second))
            digest = runner.sha(target)
            check = runner.recheck(target, work, meta, opts, digest)
            self.assertEqual(check["frames"], 144)
            self.assertTrue((work/"residuals.csv").is_file())
            self.assertFalse(list((work/"recheck").glob("*.masks")))
            self.assertEqual(runner.load(work/"gpu-recheck.json")["phase"], "recheck")
            with patch.object(runner, "dispatch", side_effect=lambda tasks,*_: self.assertFalse(tasks)):
                self.assertEqual(check, runner.recheck(target, work, meta, opts, digest))
            with self.assertRaisesRegex(ValueError, "Recheck input changed"):
                runner.recheck(target, work, meta, opts, "changed")
            directory=root/"parts"
            manifest=split_downloads(target, directory, 0.065)
            group=runner.load(manifest)["parts"]
            self.assertGreater(len(group),1)
            self.assertEqual(sum(p["video_frames"] for p in group),144)
            (directory/group[-1]["file"]).unlink()
            self.assertEqual(split_downloads(target,directory,0.065),manifest)
            self.assertTrue(all((directory/r["file"]).exists() for r in group))


if __name__=="__main__":
    unittest.main()
