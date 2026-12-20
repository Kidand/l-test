"""CFR HEVC assembly for independent segments with an optional AAC track."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

if __package__:
    from .progress_ui import progress
else:
    from progress_ui import progress


def _output(command):
    # Never relay FFmpeg diagnostics, user metadata or media to stdout/stderr.
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, check=False)
    if result.returncode:
        raise RuntimeError("Media verification failed")
    return result.stdout


def _probe(path, *options):
    return json.loads(_output(["ffprobe", "-v", "error", "-count_packets",
                               *options, "-of", "json", "-i", str(path)]))


def verify_part(path: Path, frames: int, codec="hevc") -> bool:
    """Require one independently decodable, no-reordering elementary stream."""
    try:
        if frames < 1 or codec not in ("hevc", "h264") or not Path(path).is_file():
            return False
        data = _probe(path, "-f", codec, "-select_streams", "v:0", "-show_entries",
                      "stream=codec_name,has_b_frames,nb_read_packets:packet=flags")
        video, = data["streams"]
        packets = data["packets"]
        return (video["codec_name"] == codec and video["has_b_frames"] == 0
                and int(video["nb_read_packets"]) == len(packets) == frames
                and "K" in packets[0]["flags"]
                and not any("C" in p["flags"] for p in packets))
    except (OSError, ValueError, LookupError, TypeError, RuntimeError):
        return False


def _audio_hash(path):
    digest = _output(["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-i", str(path),
                      "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-"])
    if not re.fullmatch(rb"SHA256=[a-fA-F0-9]{64}", digest.strip()):
        raise RuntimeError("Audio digest unavailable")
    return digest.strip()


def run_ffmpeg_progress(command, desc, frames, *, cwd=None):
    """Stream only FFmpeg's numeric progress, never its media or diagnostics."""
    cmd = [command[0], "-nostats", "-stats_period", "1", "-progress", "pipe:1", *command[1:]]
    last = None
    ended = False
    with progress(desc, frames, unit="frame") as bar, subprocess.Popen(
            cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL) as proc:
        try:
            for line in proc.stdout:
                key, _, value = line.strip().partition(b"=")
                if key == b"frame" and value.strip().isdigit():
                    current = int(value)
                    if last is None or current > last:
                        bar.update(min(current, frames) - min(last or 0, frames))
                    last = current
                elif key == b"progress" and value == b"end":
                    ended = True
            if proc.wait() or last != frames or not ended:
                raise RuntimeError(f"{desc} failed or reported an unexpected frame count")
        finally:
            if proc.poll() is None:
                proc.kill()


def _join(parts, source, target, fps):
    # Each part starts at a keyframe and has no B-frames. A single timestamp
    # counter avoids the per-segment rounding and AAC priming of container cuts.
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-copyts",
        "-f", "hevc", "-framerate", str(fps), "-i", "pipe:0", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?", "-map_metadata", "-1", "-map_chapters", "-1",
        "-c", "copy", "-tag:v", "hvc1",
        "-bsf:v", f"setts=ts=N/({fps}*TB):duration=1/({fps}*TB)",
        "-video_track_timescale", str(fps * 3000), "-avoid_negative_ts", "disabled",
        "-movflags", "+faststart", "-f", "mp4", str(target),
    ]
    total = sum(Path(part).stat().st_size for part in parts)
    with progress("Mux", total, unit="B", unit_scale=True) as bar, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL) as mux:
        try:
            for part in parts:
                with Path(part).open("rb") as stream:
                    while block := stream.read(4 << 20):
                        mux.stdin.write(block)
                        bar.update(len(block))
            mux.stdin.close()
            if mux.wait():
                raise RuntimeError("Mux failed")
        except BaseException:
            if mux.poll() is None:
                mux.kill()
            raise


def _validate(source, target, fps, frames, width, height):
    fields = ("stream=codec_type,codec_name,codec_tag_string,avg_frame_rate,start_time,"
              "duration,nb_read_packets,nb_frames,width,height,channels,sample_rate")
    audio_in = _probe(source, "-select_streams", "a:0", "-show_entries", fields)["streams"]
    video, *audio_out = _probe(target, "-show_entries", fields)["streams"]
    if not (video["codec_type"] == "video" and video["codec_name"] == "hevc"
            and video["codec_tag_string"] == "hvc1"
            and int(video["nb_read_packets"]) == int(video["nb_frames"]) == frames
            and (video["width"], video["height"]) == (width, height)
            and Fraction(video["avg_frame_rate"]) == fps
            and abs(float(video["start_time"])) < 0.001
            and abs(float(video["duration"]) - frames / fps) < 0.001):
        raise RuntimeError("Video timeline check failed")
    if len(audio_in) != len(audio_out):
        raise RuntimeError("Audio stream count changed")
    if audio_in:
        original, audio = audio_in[0], audio_out[0]
    if audio_in and not (original["codec_name"] == audio["codec_name"] == "aac"
            and all(audio[k] == original[k] for k in ("channels", "sample_rate", "nb_read_packets"))
            and all(abs(float(audio[k]) - float(original[k])) <= 0.002 for k in ("start_time", "duration"))
            and _audio_hash(source) == _audio_hash(target)):
        raise RuntimeError("AAC stream check failed")
    # Decode through a null sink, with no frames, sound, or thumbnails saved.
    run_ffmpeg_progress(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "4",
                         "-i", str(target), "-map", "0:v:0", "-map", "0:a:0?",
                         "-fps_mode", "passthrough", "-f", "null", "-"],
                        "Verify decode", frames)


def finalize(parts: list[Path], source: Path, dest: Path, fps: int, frames: int,
             width: int, height: int) -> Path:
    """Publish validated parts as one MP4, without replacing any existing path."""
    source, dest = Path(source), Path(dest)
    if not parts or not fps or int(fps) != fps or min(fps, frames, width, height) <= 0:
        raise ValueError("Invalid CFR job")
    if os.path.lexists(dest):
        raise FileExistsError("Destination already exists")
    stage = "Setup"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".mux-") as tmp:
            target = Path(tmp) / "video.mp4"
            stage = "Mux"
            _join(parts, source, target, int(fps))
            stage = "Verification"
            _validate(source, target, int(fps), frames, width, height)
            stage = "Publication"
            target.chmod(0o600)
            with target.open("rb") as f:
                os.fsync(f.fileno())
            # Same filesystem. The link appears atomically or fails with EEXIST.
            os.link(target, dest)
    except FileExistsError:
        raise FileExistsError("Destination already exists") from None
    except Exception:
        raise RuntimeError(f"{stage} of the final video failed") from None
    return dest
