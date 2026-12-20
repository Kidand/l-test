from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kukkiri.errors import FFmpegError, SourceTruncated
from kukkiri.tools import tool
from kukkiri.video_io import FROM_BGR, TO_BGR, frame_rate_mode, probe
from kukkiri.video_io_gpu import VBR_PEAK, SharedFrameStore

TAIL_S = 3.0
REORDERED = 2


def _lost_at_end(video: Path, lost: int, fps: float) -> bool:
    try:
        length = probe(video)["video_duration"]
        for part in (["-read_intervals", f"{max(0.0, length - TAIL_S):.3f}%+{length + 1:.3f}"], []):
            proc = subprocess.run([tool("ffprobe"), "-v", "quiet", "-select_streams", "v:0", *part, "-show_entries",
                                   "frame=best_effort_timestamp_time:stream=start_time", "-of", "json", str(video)],
                                  capture_output=True, encoding="utf-8", errors="replace")
            j = json.loads(proc.stdout, strict=False)
            times = sorted(float(f["best_effort_timestamp_time"]) for f in j.get("frames", []))
            if times:
                break
        n = round((float(j["streams"][0]["start_time"]) + length - times[0]) * fps)
    except (OSError, FFmpegError, ValueError, LookupError):
        return False
    missing = set(range(n)) - {round((t - times[0]) * fps) for t in times}
    return len(times) + lost == n and len(missing) == lost and min(missing) >= n - lost - REORDERED


class FfmpegFrameStore(SharedFrameStore):

    def __init__(self, video: Path, batch: int = 8, scale_to: tuple[int, int] | None = None,
                 budget_bytes: int = 6 << 30, min_window: int = 256, stride: int = 1, ffmpeg: str = "ffmpeg",
                 start: int = 0, end: int | None = None, matrix: str | None = None):
        info = probe(video)
        self.video, self.ffmpeg, self.stride, self.device, self.batch = video, ffmpeg, stride, "cpu", batch
        self._src_hw = self.hw = (info["height"], info["width"])
        self._expected, self._src_fps = info["nb_frames"], info["fps"]
        total = info["nb_frames"] or round(info["fps"] * info["duration"])
        self._first, self._end = -(-start // stride) * stride, end
        self._matrix = matrix
        self._seek = self._first if end is not None and self._src_fps else 0
        if self._end is not None:
            self._expected = self._end - self._seek
        self.n = len(range(self._first, total if end is None else end, stride))
        self.fps = info["fps"] / stride
        self.scale_to = None if scale_to is None or tuple(scale_to) == self.hw else tuple(scale_to)
        if self.scale_to is not None:
            self.hw = self.scale_to
        self.max_window = max(min_window, int(budget_bytes // (self.hw[0] * self.hw[1] * 3)))
        self._buf: dict = {}
        self._cv = threading.Condition()
        self._head = self._low = self.decoded = 0
        self._done = False
        self._stopped = False

    def _batches(self):
        h, w = self._src_hw
        hw = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" and "LTEST_CRF" not in os.environ else []
        seek = ["-ss", f"{self._seek/self._src_fps:.9f}"] if self._seek else []
        limit = ["-frames:v", str(self._expected)] if self._end is not None else []
        convert = TO_BGR.replace("bt601", "bt709") if self._matrix == "bt709" else TO_BGR
        cmd = [self.ffmpeg, "-loglevel", "error", "-threads", "2", "-filter_threads", "1", *hw, *seek, "-noautorotate", "-i", str(self.video), "-map", "0:v:0",
               *limit, *frame_rate_mode(self.ffmpeg, "passthrough"), "-vf", convert, "-f", "rawvideo", "-"]
        err = tempfile.TemporaryFile()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
        got = 0
        try:
            while True:
                buf = np.empty((self.batch, h, w, 3), np.uint8)
                mv, off = memoryview(buf).cast("B"), 0
                while off < buf.nbytes:
                    k = p.stdout.readinto(mv[off:])
                    if not k:
                        break
                    off += k
                n = off // (h * w * 3)
                got += n
                if n:
                    yield buf[:n]
                if n < self.batch:
                    break
            rc = p.wait()
            err.seek(0)
            why = err.read().decode(errors="replace")[-2000:]
            if not got:
                raise FFmpegError(f"no frames could be read from {self.video.name} ({rc}): {why}")
            lost = self._expected - got
            if self._end is not None and (rc or lost):
                raise FFmpegError("The requested CFR frame range did not decode completely")
            if (rc or why) and lost > 0 and not (lost <= 2 and _lost_at_end(self.video, lost, self._src_fps)):
                raise SourceTruncated(got, self._expected, self._src_fps)
        finally:
            if p.poll() is None:
                p.kill()
            p.stdout.close()
            p.wait()
            err.close()

    def iter_batches(self):
        src = self._seek
        try:
            for batch in self._batches():
                keep = [k for k in range(len(batch)) if (src + k) % self.stride == 0 and src + k >= self._first
                        and (self._end is None or src + k < self._end)]
                src += len(batch)
                if not keep:
                    if self._end is not None and src >= self._end:
                        break
                    continue
                with self._cv:
                    while self._head - self._low > self.max_window and not self._stopped:
                        self._cv.wait(timeout=0.5)
                if self._stopped:
                    return
                out = [torch.from_numpy(batch[k].copy()) for k in keep]
                if self.scale_to is not None:
                    out = [F.interpolate(t[None].permute(0, 3, 1, 2).float(), size=self.scale_to, mode="area").round().clamp(0, 255)
                           .to(torch.uint8)[0].permute(1, 2, 0).contiguous() for t in out]
                with self._cv:
                    for t in out:
                        self._buf[self._head] = t
                        self._head += 1
                    self.decoded = self._head
                    self._cv.notify_all()
                yield out
        finally:
            with self._cv:
                self._done = True
                self.n = self._head
                self._cv.notify_all()

    def iter_ordered(self):
        """Yield owned frame views when cached LTX windows replace random input access."""
        if self._end is None or self.stride != 1 or self.scale_to is not None:
            raise ValueError("Ordered replay requires an unscaled CFR segment")
        for batch in self._batches():
            # _batches allocates a fresh array on every iteration. The tensor
            # retains its owner until the ordered writer has consumed it.
            for frame in torch.from_numpy(batch):
                self.decoded += 1
                yield frame


def encoder_args(codec: str, qp: int, max_bitrate: int | None) -> list[str]:
    hevc = codec == "hevc"
    if hevc and "LTEST_CRF" in os.environ:
        # Adjust row-level parallelism only. Keep the frame lookahead,
        # inter-frame coding and CRF identical on every encoder.
        pools = int(os.environ.get("LTEST_X265_POOLS", "2"))
        if not 1 <= pools <= 16:
            raise ValueError("LTEST_X265_POOLS must be in 1..16")
        return ["-c:v", "libx265", "-preset", "fast", "-crf", os.environ["LTEST_CRF"],
                "-threads", "2", "-x265-params",
                f"bframes=0:open-gop=0:repeat-headers=1:pools={pools}:frame-threads=2:log-level=error"]
    if sys.platform == "darwin":
        vt = ["-c:v", "hevc_videotoolbox"] if hevc else ["-c:v", "h264_videotoolbox", "-profile:v", "high"]
        if not hevc:
            # Signal left-sited chroma so decoders align the 4:2:0 samples correctly.
            vt.extend(["-bsf:v", "h264_metadata=chroma_sample_loc_type=0"])
        return [*vt, *(["-b:v", str(max_bitrate)] if max_bitrate else ["-q:v", "80"])]
    lib = ["-c:v", "libx265" if hevc else "libx264", "-preset", "veryfast"]
    if max_bitrate:
        peak = str(int(max_bitrate * VBR_PEAK))
        return [*lib, "-b:v", str(int(max_bitrate)), "-maxrate", peak, "-bufsize", peak]
    return [*lib, "-crf", str(qp + 5 if hevc else qp)]


class FfmpegVideoWriter:

    def __init__(self, width: int, height: int, fps: float, qp: int, stream, max_bitrate: int | None = None,
                 idr_period: int | None = None, ffmpeg: str = "ffmpeg", codec: str = "h264", matrix: str | None = None):
        enc = encoder_args(codec, qp, max_bitrate)
        convert = FROM_BGR
        if matrix == "bt709":
            convert = FROM_BGR.replace("bt601", "bt709").replace("colorspace=unknown", "colorspace=bt709")
        cmd = [ffmpeg, "-loglevel", "error", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}",
               "-i", "-", "-vf", convert, *enc,
               "-bf", "0", *(["-g", str(idr_period)] if idr_period else []), "-f", codec, "-"]
        self._err = tempfile.TemporaryFile()
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stream, stderr=self._err)
        self.n = 0

    def write(self, frame_bgr: torch.Tensor) -> None:
        try:
            self._p.stdin.write(np.ascontiguousarray(frame_bgr.cpu().numpy()).data)
        except OSError:
            raise FFmpegError(self._errors()) from None
        self.n += 1

    def close(self) -> None:
        try:
            self._p.stdin.close()
        except OSError:
            pass
        try:
            if self._p.wait() != 0:
                raise FFmpegError(self._errors())
        finally:
            self._err.close()

    def _errors(self) -> str:
        rc = self._p.wait()
        self._err.seek(0)
        return f"ffmpeg encoder ended ({rc}): " + self._err.read().decode(errors="replace")[-2000:]

    def abort(self) -> None:
        self._p.kill()
        self._p.wait()
        self._err.close()
