"""Synthetic CFR HEVC and AAC packet joins. No external media or model required."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bin"), str(ROOT)]

FPS, GOP, RATE = 30, 11, 44100
WIDTH, HEIGHT = 192, 128


def _ff(*args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", *map(str, args)])


def make_parts(root, count=27, audio=True):
    """Create independent keyframe cuts and reset audio at the nearest AAC packet."""
    root = Path(root)
    directory = root / "input"
    directory.mkdir(parents=True)
    source = root / "original.mp4"
    total = count * GOP
    cuts = list(range(GOP, total, GOP))
    # Offset the native AAC encoder's priming packet so the first packet starts at zero.
    tone = ["-f", "lavfi", "-i", f"sine=frequency=500:sample_rate={RATE}",
            "-af", "asetpts=PTS+1024", "-c:a", "aac"] if audio else []
    _ff("-f", "lavfi", "-i", f"testsrc2=size={WIDTH}x{HEIGHT}:rate={FPS}", *tone,
        "-t", f"{total/FPS:.9f}", "-c:v", "libx265", "-preset", "ultrafast", "-tag:v", "hvc1",
        "-x265-params", f"keyint={GOP}:min-keyint={GOP}:open-gop=0:scenecut=0:bframes=2:"
        "b-adapt=0:pools=1:frame-threads=1:log-level=error",
        "-avoid_negative_ts", "disabled", "-movie_timescale", RATE, source)

    def split(track, ends, pattern):
        _ff("-i", source, "-map", track, "-c", "copy", "-avoid_negative_ts", "disabled",
            "-f", "segment", "-segment_frames", ",".join(map(str, ends or [total * 2])),
            "-reset_timestamps", 1, "-segment_format", "mp4", "-segment_start_number", 1,
            "-segment_format_options", f"avoid_negative_ts=disabled:movie_timescale={RATE}", root / pattern)

    split("0:v:0", cuts, "video-%04d.mp4")
    if audio:
        split("0:a:0", [round(n * RATE / FPS / 1024) for n in cuts], "audio-%04d.m4a")
    rows = []
    packets = 0
    for i in range(1, count + 1):
        path = directory / f"part-{i:04d}.mp4"
        video = root / f"video-{i:04d}.mp4"
        if audio:
            _ff("-i", video, "-i", root / f"audio-{i:04d}.m4a", "-map", "0:v", "-map", "1:a",
                "-c", "copy", "-avoid_negative_ts", "disabled", "-movie_timescale", RATE, path)
        else:
            video.rename(path)
        with av.open(str(path)) as media:
            n_audio = media.streams.audio[0].frames if audio else 0
            assert media.streams.video[0].frames == GOP
            assert all(s.start_time == 0 for s in media.streams)
        rows.append(dict(file=path.name, bytes=path.stat().st_size, start_frame=(i-1)*GOP, frames=GOP,
                         duration_s=round(GOP/FPS, 6), audio_packets=n_audio,
                         start_offset_ms=round((packets*1024/RATE - (i-1)*GOP/FPS)*1000, 4) if audio else 0,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        packets += n_audio
    manifest = dict(parts=count, frames=total, audio_packets=packets, files=rows)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "SHA256SUMS").write_text("".join(f"{r['sha256']}  {r['file']}\n" for r in rows))
    return source, directory


def _streams(path):
    """Per-stream digests include packet sizes, exact timestamps, and payloads."""
    with av.open(str(path)) as media:
        hashes = {s.type: hashlib.sha256() for s in media.streams}
        for p in media.demux():
            if not p.size:
                continue
            h = hashes[p.stream.type]
            h.update(f"{p.size} {p.pts*p.time_base} {p.dts*p.time_base}\n".encode())
            h.update(memoryview(p))
        return {kind: h.hexdigest() for kind, h in hashes.items()}


def _decode(path, start, count):
    return _ff("-threads", 1, "-ss", f"{start/FPS:.9f}", "-i", path, "-map", "0:v:0",
               "-frames:v", count, "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-")


class InputPartsTests(unittest.TestCase):
    def test_join_27_and_seek_across_boundaries(self):
        from input_parts import prepare
        from h100 import probe

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, directory = make_parts(root)
            work = root / "work"
            work.mkdir()
            merged = prepare(directory, work, expected_parts=27)
            self.assertEqual(merged, work / "input.mp4")
            self.assertEqual(_streams(merged), _streams(source))
            meta = probe(merged)
            self.assertEqual((meta["frames"], meta["fps"]), (27 * GOP, FPS))
            decoded = _decode(source, 0, 27 * GOP)
            stride = WIDTH * HEIGHT
            self.assertEqual(len(decoded), 27 * GOP * stride)
            for boundary in (26, 1, 14, 7):
                a = boundary * GOP - 3
                raw = _decode(merged, a, 7)
                self.assertEqual(len(raw), 7 * stride)
                self.assertTrue(raw == decoded[a*stride:(a+7)*stride], f"Boundary {boundary} differs")
            # Resuming after a later phase should reuse the validated input.
            before = merged.stat()
            self.assertEqual(prepare(directory, work, expected_parts=27), merged)
            after = merged.stat()
            self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))

    def test_video_only(self):
        from input_parts import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, directory = make_parts(root, count=3, audio=False)
            work = root / "work"
            work.mkdir()
            self.assertEqual(_streams(prepare(directory, work)), _streams(source))

    def test_pause_does_not_publish_partial_input(self):
        from input_parts import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, directory = make_parts(root, count=3)
            work = root / "work"
            work.mkdir()
            pause = work / "pause"

            def interrupt(done, total):
                if done == 1:
                    pause.touch()

            with self.assertRaises(SystemExit):
                prepare(directory, work, notify=interrupt)
            self.assertFalse((work / "input.mp4").exists())
            self.assertFalse((work / "input-parts.json").exists())
            self.assertFalse(list(work.glob(".join-*")))
            pause.unlink()
            merged = prepare(directory, work)
            self.assertEqual(_streams(merged), _streams(source))
            # A truncated cache must never be returned as a usable input.
            merged.write_bytes(b"truncated")
            self.assertEqual(_streams(prepare(directory, work)), _streams(source))

    def test_manifest_counts_must_match_actual_streams(self):
        from input_parts import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, directory = make_parts(root, count=3)
            work = root / "work"
            work.mkdir()
            path = directory / "manifest.json"
            original = path.read_text()
            for field in ("frames", "audio_packets"):
                manifest = json.loads(original)
                # Keep the totals and ranges consistent to exercise actual stream checks.
                manifest["files"][0][field] -= 1
                manifest["files"][1][field] += 1
                if field == "frames":
                    manifest["files"][1]["start_frame"] -= 1
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    prepare(directory, work)
                self.assertFalse((work / "input.mp4").exists())


if __name__ == "__main__":
    unittest.main()
