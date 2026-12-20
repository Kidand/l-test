"""Assemble split MP4 packets on a single seekable timeline, without decoding."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import av

from long_scan import save
from parts_index import read_index
from progress_ui import progress


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _streams(src):
    if len(src.streams.video) != 1 or len(src.streams.audio) > 1:
        raise ValueError("Expected one video stream and at most one AAC stream per part")
    video = src.streams.video[0]
    audio = src.streams.audio[0] if src.streams.audio else None
    codec = video.codec_context
    rate = video.average_rate
    if (codec.name not in ("hevc", "h264") or not rate or rate.denominator != 1
            or video.time_base.numerator != 1 or video.time_base.denominator % rate.numerator
            or not video.frames or video.start_time != 0):
        raise ValueError("Expected zero-based, integer CFR HEVC or H.264 inputs")
    key = (rate, video.time_base, codec.name, codec.extradata, codec.width, codec.height,
           codec.pix_fmt, codec.colorspace, codec.color_range)
    if audio is not None:
        ac = audio.codec_context
        if (ac.name != "aac" or not ac.sample_rate or audio.time_base != Fraction(1, ac.sample_rate)
                or not ac.frame_size):
            raise ValueError("Expected AAC with a sample-based time base")
        key += (ac.extradata, ac.sample_rate, ac.frame_size, ac.layout.name)
    return video, audio, key


def _hash_packet(hashes, p):
    # Include framing and both presentation and decode timestamps (B-frames).
    hashes[p.stream.type].update(struct.pack(">Qqq", p.size, p.pts, p.dts))
    hashes[p.stream.type].update(memoryview(p))


def _verify(path, hashes, times, frames, packets):
    result = {k: hashlib.sha256() for k in hashes}
    with av.open(str(path)) as media:
        if ({s.type: s.time_base for s in media.streams} != times
                or media.streams.video[0].frames != frames
                or (packets and media.streams.audio[0].frames != packets)):
            raise RuntimeError("Joined stream layout or packet counts changed")
        with progress("Verify joined packets", frames + packets, unit="pkt") as bar:
            for packet in media.demux():
                if packet.size:
                    _hash_packet(result, packet)
                    bar.update(1)
    if any(result[k].digest() != h.digest() for k, h in hashes.items()):
        raise RuntimeError("Joined packet timestamps or compressed data changed")


def _join(directory, rows, path, work, notify):
    frames = packets = 0
    first_dts = audio_origin = None
    reference = None
    hashes, times, streams = {}, {}, {}
    options = {"avoid_negative_ts": "disabled"}
    with av.open(str(path), "w", format="mp4", options=options) as out, \
            progress("Join input", len(rows), unit="part") as bar:
        for number, row in enumerate(rows, 1):
            if (work/"pause").exists():
                raise SystemExit("Paused before processing. Repeat the command to prepare the input.")
            with av.open(str(directory/row["file"]), format="mov",
                         options={"protocol_whitelist": "file"}) as src:
                video, audio, layout = _streams(src)
                fps = video.average_rate.numerator
                step = video.time_base.denominator // fps
                if reference is None:
                    reference = layout
                    for s in (video, audio):
                        if s is None:
                            continue
                        streams[s.type] = out.add_stream_from_template(s)
                        streams[s.type].time_base = s.time_base
                        times[s.type] = s.time_base
                        hashes[s.type] = hashlib.sha256()
                elif layout != reference:
                    raise ValueError(f"Incompatible video or audio stream in part {number}")
                if row["frames"] is not None and row["frames"] != video.frames:
                    raise ValueError(f"Manifest frame count mismatch in part {number}")
                seen = bytearray(video.frames)
                nv = na = 0
                if audio is not None:
                    samples = audio.codec_context.frame_size
                for p in src.demux(video, *([audio] if audio is not None else [])):
                    if not p.size:
                        continue
                    if p.is_corrupt or p.pts is None or p.dts is None:
                        raise ValueError(f"Invalid input packet in part {number}")
                    kind = p.stream.type
                    if kind == "video":
                        if nv == 0 and (not p.is_keyframe or p.pts != 0):
                            raise ValueError(f"Part {number} must start on a video keyframe")
                        if first_dts is None:
                            first_dts = p.dts
                        fi, remainder = divmod(p.pts, step)
                        if (remainder or not 0 <= fi < video.frames or seen[fi]
                                or p.dts != first_dts + nv*step):
                            raise ValueError(f"Discontinuous CFR video in part {number}")
                        seen[fi] = 1
                        p.pts += frames*step
                        p.dts += frames*step
                        p.duration = step
                        nv += 1
                    else:
                        # These are packet cuts of one AAC stream. Each part has a
                        # local clock; never round an AAC cut to the video duration.
                        if audio_origin is None:
                            audio_origin = p.pts
                            if audio_origin not in (0, -samples):
                                raise ValueError("Unsupported AAC lead-in")
                        local = (audio_origin if number == 1 else 0) + na*samples
                        if p.pts != local or p.dts != local:
                            raise ValueError(f"AAC gap or repeated encoder delay in part {number}")
                        p.pts = p.dts = audio_origin + (packets+na)*samples
                        if number < len(rows) or not p.duration:
                            p.duration = samples
                        na += 1
                    _hash_packet(hashes, p)
                    p.stream = streams[kind]
                    out.mux(p)
                if (nv != video.frames or (audio is not None and not na)
                        or row["audio_packets"] not in (None, na)):
                    raise ValueError(f"Unexpected packet count in part {number}")
                frames += nv
                packets += na
                if audio is not None:
                    drift = abs((audio_origin + packets*samples)*fps - frames*audio.codec_context.sample_rate)
                    if drift > 2*samples*fps:
                        raise ValueError(f"Audio and video timelines diverge at part {number}")
            bar.update(1)
            if notify:
                notify(number, len(rows))
    _verify(path, hashes, times, frames, packets)
    return frames, packets


def check_inputs(directory: Path, work: Path, expected_parts=None):
    """Validate the same ordered upload on resume, including after source cleanup."""
    rows = read_index(directory, expected_parts)
    target = work/"input.mp4"
    receipt = work/"input-parts.json"
    if target.is_symlink() or receipt.is_symlink():
        raise ValueError("Refusing a linked source cache")
    prior = json.loads(receipt.read_text()) if receipt.exists() else None
    if prior is not None and prior["files"] != rows:
        raise ValueError("Numbered inputs changed. Use a new --job-name.")
    if prior is None and (target.exists() or (work/"source.json").exists()):
        raise ValueError("Unrelated job already exists. Use a new --job-name.")
    return rows, prior


def prepare(directory: Path, work: Path, expected_parts=None, *, notify=None) -> Path:
    """Called under the job lock. Publish only a complete, packet-verified cache."""
    rows, prior = check_inputs(directory, work, expected_parts)
    if notify:
        notify(0, len(rows))
    target = work/"input.mp4"
    receipt = work/"input-parts.json"
    if prior is not None and target.is_file() and _sha(target) == prior["sha256"]:
        if notify:
            notify(len(rows), len(rows))
        return target

    with tempfile.TemporaryDirectory(dir=work, prefix=".join-") as tmp:
        stage = Path(tmp)/"joined.mp4"
        frames, packets = _join(directory, rows, stage, work, notify)
        stage.chmod(0o600)
        with stage.open("rb") as f:
            os.fsync(f.fileno())
        state = dict(files=rows, frames=frames, audio_packets=packets, sha256=_sha(stage))
        if prior is not None and prior != state:
            raise RuntimeError("Joined input differs from the previous run. Use a new --job-name.")
        # Write the receipt first so an interruption can always rebuild the cache.
        save(receipt, state)
        stage.replace(target)
    return target
