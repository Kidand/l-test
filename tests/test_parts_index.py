"""Integrity checks on synthetic byte strings. No video decoder required."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"bin"))
from parts_index import read_index


class PartsIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = []
        for i in range(1, 28):
            name = f"part-{i:04d}.mp4"
            data = bytes([i]) * 8
            self.files.append(dict(file=name, bytes=8, sha256=hashlib.sha256(data).hexdigest(),
                                   start_frame=(i-1)*3, frames=3, audio_packets=5))
        for i, item in reversed(list(enumerate(self.files, 1))):
            (self.root/item["file"]).write_bytes(bytes([i]) * 8)
        self.manifest = self.root/"manifest.json"
        self.sums = self.root/"SHA256SUMS"
        self.data = dict(parts=27, frames=81, audio_packets=135, files=self.files)
        self.checksums = "".join(f"{f['sha256']}  {f['file']}\n" for f in self.files)

    def test_order_without_receipts_and_count_check(self):
        for name in (".DS_Store", "._part-0001.mp4", "notes.txt", "unrelated.mp4"):
            (self.root/name).touch()
        rows = read_index(self.root, 27)
        self.assertEqual(rows, [dict(row, frames=None, audio_packets=None, start_frame=None) for row in self.files])
        (self.root/"part-0027.mp4").unlink()
        with self.assertRaisesRegex(ValueError, "Expected 27"):
            read_index(self.root, 27)

    def test_integrity(self):
        self.manifest.write_text(json.dumps(self.data))
        self.sums.write_text(self.checksums)
        self.assertEqual(read_index(self.root, 27), self.files)
        self.sums.unlink()
        self.assertEqual(read_index(self.root), self.files)
        (self.root/"part-0007.mp4").write_bytes(b"abcdefgh")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_index(self.root)

    def test_bad_receipts(self):
        files = self.files
        for change in (dict(frames=80), dict(audio_packets=136), dict(parts=26),
                       dict(files=files[:-1]), dict(files=files[::-1]),
                       dict(files=[dict(files[0], start_frame=1), *files[1:]]),
                       dict(files=[dict(files[0], file="../part-0001.mp4"), *files[1:]]),
                       dict(files=[dict(files[0], bytes=9), *files[1:]])):
            self.manifest.write_text(json.dumps(dict(self.data, **change)))
            with self.assertRaises(ValueError):
                read_index(self.root)
        self.manifest.unlink()
        for sums in (self.checksums * 2, self.checksums.splitlines()[0], self.checksums.replace("0001", "0000"),
                     "0" * 64 + self.checksums[64:]):
            self.sums.write_text(sums)
            with self.assertRaises(ValueError):
                read_index(self.root)

    def test_reject_links_gaps_and_ambiguous_names(self):
        for bad in ("part-0000.mp4", "part-0001 (1).mp4", "part-1.mp4", "part-0029.mp4", "part-00001.mp4"):
            path = self.root/bad
            path.touch()
            with self.assertRaises(ValueError):
                read_index(self.root)
            path.unlink()
        self.sums.symlink_to("absent")
        with self.assertRaisesRegex(ValueError, "regular"):
            read_index(self.root)
        self.sums.unlink()
        current = self.root/"part-0010.mp4"
        current.unlink()
        with self.assertRaisesRegex(ValueError, "0010"):
            read_index(self.root)
        current.symlink_to("part-0011.mp4")
        with self.assertRaisesRegex(ValueError, "regular"):
            read_index(self.root)


if __name__ == "__main__":
    unittest.main()
