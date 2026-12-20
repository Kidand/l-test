"""Split an assembled HEVC MP4 into independently playable, size-targeted downloads."""
from __future__ import annotations

import argparse
import bisect
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .long_mux import run_ffmpeg_progress
    from .progress_ui import progress
else:
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from long_mux import run_ffmpeg_progress
    from progress_ui import progress


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def streams(path):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_type,codec_name,has_b_frames,duration", "-of", "json", str(path)
    ], stderr=subprocess.DEVNULL)
    tracks = json.loads(raw)["streams"]
    video, = [s for s in tracks if s["codec_type"] == "video"]
    audio = [s for s in tracks if s["codec_type"] == "audio"]
    if video["codec_name"] != "hevc" or video["has_b_frames"]:
        raise ValueError("The downloader requires the assembled no-B-frame HEVC stream")
    if len(audio) > 1 or any(s["codec_name"] != "aac" for s in audio):
        raise ValueError("Expected at most one AAC track")
    return video, audio[0]["index"] if audio else None


def inspect_mp4(path):
    """Each boundary has the cumulative video-frame count and total A/V payload bytes."""
    v, audio = streams(path)
    cmd = ["ffprobe", "-v", "error", "-show_entries",
           "packet=stream_index,size,flags:packet_side_data=", "-of", "csv=p=0", str(path)]
    boundaries = []
    frames = packets = payload = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            for line in proc.stdout:
                if not line.strip():
                    continue
                index, size, flags, *_ = line.split(b",")
                i = int(index)
                if i == v["index"]:
                    if b"K" in flags:
                        boundaries.append((frames, payload if frames else 0))
                    frames += 1
                elif i == audio:
                    packets += 1
                else:
                    continue
                if b"C" in flags:
                    raise ValueError("Corrupt packet")
                payload += int(size)
            if proc.wait():
                raise RuntimeError("Packet verification failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    if not boundaries or boundaries[0][0] != 0:
        raise ValueError("Video must start on a keyframe")
    boundaries.append((frames, payload))
    return boundaries, packets, float(v["duration"])


def plan(boundaries, file_bytes, target_bytes):
    """Choose nearest GOP cuts, scaling the payload target for MP4 overhead."""
    sizes = [b[1] for b in boundaries]
    target = target_bytes * sizes[-1] / file_bytes
    i, ends = 0, []
    while i < len(sizes) - 1:
        goal = sizes[i] + target
        j = bisect.bisect_left(sizes, goal, lo=i + 1)
        if j == len(sizes) or (j > i + 1 and goal - sizes[j-1] < sizes[j] - goal):
            j -= 1
        # Avoid a tiny final download if the current one is close enough.
        if sizes[-1] - sizes[j] < 0.08 * target and sizes[-1] - sizes[i] <= 1.1 * target:
            j = len(sizes) - 1
        ends.append(boundaries[j][0])
        i = j
    return ends


def _segment(src, dest, ends, first=1):
    # FFmpeg's segment_frames indexes reference video packets starting at zero.
    # A cut at EOF prevents the muxer's default two-second split for a single part.
    cuts = ",".join(map(str, ends[:-1] or ends))
    if len(cuts) > 60000:
        # Bound argv even for unusually many downloads or a small requested size.
        n = len(ends) // 2
        mid = ends[n-1]
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            sub = Path(tmp)
            _segment(src, sub, [mid, ends[-1]])
            _segment(sub/"part-0001.mp4", dest, ends[:n], first)
            _segment(sub/"part-0002.mp4", dest, [v-mid for v in ends[n:]], first+n)
        return
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-i", str(src),
           "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1", "-map_chapters", "-1",
           "-c", "copy", "-tag:v", "hvc1", "-avoid_negative_ts", "disabled",
           "-f", "segment", "-reference_stream", "v:0", "-segment_format", "mp4",
           "-segment_format_options", "movflags=+faststart:avoid_negative_ts=disabled",
           "-reset_timestamps", "1", "-segment_frames", cuts, "-segment_start_number", str(first),
           "part-%04d.mp4"]
    run_ffmpeg_progress(cmd, "Split MP4", ends[-1], cwd=dest)


def _check_part(path, start, end, index):
    boundaries, audio, duration = inspect_mp4(path)
    if boundaries[-1][0] != end - start:
        raise RuntimeError(f"Unexpected frame count in part {index}")
    # The assembled MP4 was already fully decoded. Check each MP4's decoder startup
    # independently so a fragment cannot silently depend on the preceding frames.
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
                    "-threads", "2", "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
                    "-f", "null", "-"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dict(number=index, file=path.name, bytes=path.stat().st_size, sha256=sha256(path),
                start_frame=start, video_frames=end-start, duration_seconds=duration, audio_packets=audio)


def _publish(source, directory, target_mb):
    manifest = directory/"manifest.json"
    identity = dict(version=1, source_sha256=sha256(source), source_bytes=source.stat().st_size,
                    target_mb=target_mb)
    if manifest.is_symlink():
        raise FileExistsError("Refusing a linked manifest")
    if manifest.exists():
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        if any(prior.get(k) != v for k, v in identity.items()):
            raise FileExistsError("Choose a separate download directory for another source or size")
        valid = bool(prior["parts"])
        with progress("Check existing parts", len(prior["parts"]), unit="part") as bar:
            for i, row in enumerate(prior["parts"], 1):
                path = directory/f"part-{i:04d}.mp4"
                if path.name != row["file"] or path.is_symlink():
                    raise ValueError("Invalid part in download directory")
                if not path.exists():
                    valid = False
                elif sha256(path) != row["sha256"]:
                    raise FileExistsError(f"Changed part {i}; preserve it in a separate directory before retrying")
                bar.update(1)
        if valid:
            return manifest
    points, audio, _ = inspect_mp4(source)
    ends = plan(points, identity["source_bytes"], target_mb * 1_000_000)
    with tempfile.TemporaryDirectory(prefix=".split-", dir=directory) as scratch:
        stage = Path(scratch)
        _segment(source, stage, ends)
        if len(list(stage.glob("part-*.mp4"))) != len(ends):
            raise RuntimeError("Unexpected number of output parts")
        rows = []
        start = 0
        with progress("Verify parts", len(ends), unit="part") as bar:
            for i, end in enumerate(ends, 1):
                row = _check_part(stage/f"part-{i:04d}.mp4", start, end, i)
                rows.append(row)
                start = end
                bar.update(1)
        if sum(row["audio_packets"] for row in rows) != audio:
            raise RuntimeError("Audio packet count changed during splitting")
        data = dict(**identity, video_frames=points[-1][0], audio_packets=audio, parts=rows)
        if manifest.exists() and prior != data:
            raise RuntimeError("Regenerated parts differ from the existing manifest")
        # Publish only verified files. Hard links fail on collisions and never
        # replace unrelated material. A second run can finish a partial publication.
        for row in rows:
            out = directory/row["file"]
            if out.is_symlink() or (out.exists() and sha256(out) != row["sha256"]):
                raise FileExistsError(f"Conflicting output {row['file']}")
        for row in rows:
            out = directory/row["file"]
            if not out.exists():
                current = stage/row["file"]
                current.chmod(0o600)
                os.link(current, out)
        if not manifest.exists():
            temp = stage/manifest.name
            temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            temp.chmod(0o600)
            os.link(temp, manifest)
    return manifest


def split_downloads(source: Path, directory: Path, target_mb: float = 100) -> Path:
    """Make standalone MP4s, leaving the original intact. One MB is 1,000,000 bytes."""
    if not math.isfinite(target_mb) or target_mb < 0.000001:
        raise ValueError("target_mb must be at least one byte")
    source = Path(source).resolve(strict=True)
    directory = Path(directory).resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _publish(source, directory, target_mb)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--target-mb", type=float, default=100)
    args = parser.parse_args()
    print(split_downloads(args.source, args.directory, args.target_mb))
