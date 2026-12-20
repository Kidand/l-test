"""Exercise model transfer and verification locally, without contacting a hub."""
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kukkiri import weights
from scripts import fetch_bf16


class Reply(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status


class DownloadProgressTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.part = Path(folder.name) / "test-model.part"
        self.err = io.StringIO()
        self.enterContext(patch.object(sys, "stderr", self.err))
        self.enterContext(patch.dict(os.environ, LTEST_PROGRESS="on", KUKKIRI_WATCHABLE="0"))

    def transfer(self, expected, responses):
        with patch.object(weights.urllib.request, "urlopen", side_effect=responses) as request:
            h, got = weights._fetch("https://example.invalid/model", self.part, len(expected),
                                    lambda _: None, wait_s=0)
        self.assertEqual(got, len(expected))
        self.assertEqual(self.part.read_bytes(), expected)
        self.assertEqual(h.digest(), hashlib.sha256(expected).digest())
        return [c.args[0].get_header("Range") for c in request.call_args_list]

    def test_resume_and_retry(self):
        self.part.write_bytes(b"abc")
        replies = [Reply(b"de", 206), Reply(b"fghij", 206)]
        with patch.object(weights, "progress", wraps=weights.progress) as progress:
            self.assertEqual(self.transfer(b"abcdefghij", replies), ["bytes=3-", "bytes=5-"])
        self.assertEqual([c.kwargs["initial"] for c in progress.call_args_list
                          if c.args[0].startswith("Download")], [3, 5])
        self.assertIn("100%", self.err.getvalue())

    def test_server_ignoring_range_restarts_at_zero(self):
        self.part.write_bytes(b"abc")
        self.assertEqual(self.transfer(b"123456", [Reply(b"123456", 200)]), ["bytes=3-"])
        self.assertIn("0%", self.err.getvalue())
        self.assertIn("100%", self.err.getvalue())

    def test_noninteractive_and_qt(self):
        for mode, gui, output in (("auto", "0", "download: 100.0%\n"),
                                  ("off", "0", ""), ("on", "1", "\rdownload: 100.0%\n")):
            with self.subTest(mode=mode, gui=gui), patch.dict(os.environ, LTEST_PROGRESS=mode,
                                                               KUKKIRI_WATCHABLE=gui):
                self.part.unlink(missing_ok=True)
                self.err.seek(0)
                self.err.truncate()
                self.transfer(b"xyz", [Reply(b"xyz", 200)])
                self.assertEqual(self.err.getvalue(), output)

    def test_verify_bf16_keeps_sha_check(self):
        data = b"1" * (1 << 20)
        self.part.write_bytes(data)
        with patch.object(fetch_bf16, "SIZE", len(data)), patch.object(sys, "stdout", io.StringIO()):
            with patch.object(fetch_bf16, "SHA256", hashlib.sha256(data).hexdigest()):
                fetch_bf16.verify(self.part)
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                fetch_bf16.verify(self.part)
        self.assertIn("SHA256 test-model.part", self.err.getvalue())


if __name__ == "__main__":
    unittest.main()
