"""Discover a numbered source and validate its optional split receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

if __package__:
    from .progress_ui import progress
else:
    from progress_ui import progress


def _discover(directory):
    names = []
    for path in directory.iterdir():
        name = path.name
        if not name.lower().endswith(".mp4") or not re.match(r"part(?:-|[ _]?\d)", name, re.I):
            continue
        if not re.fullmatch(r"part-[0-9]{4,}\.mp4", name):
            raise ValueError("Unexpected part filename. Use part-0001.mp4, part-0002.mp4, etc.")
        if path.is_symlink() or not path.is_file():
            raise ValueError("Input parts must be regular files, not links")
        names.append(name)
    if not names:
        raise ValueError("No numbered MP4 files found. Expected part-0001.mp4")
    names.sort(key=lambda name: (len(name), name))
    for i, name in enumerate(names, 1):
        if name != f"part-{i:04d}.mp4":
            raise ValueError(f"Missing or misnumbered input part. Expected part-{i:04d}.mp4")
    return names


def _receipt(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular {path.name} file")
    return path.read_text(encoding="utf-8-sig") if path.exists() else None


def _manifest(text, names):
    if text is None:
        return {}
    data = json.loads(text)
    if (not isinstance(data, dict) or not isinstance(data.get("files"), list)
            or type(data.get("parts")) is not int or data["parts"] != len(names)
            or len(data["files"]) != len(names)):
        raise ValueError("Input manifest.json does not match the numbered parts")
    frames = packets = 0
    index = {}
    for name, row in zip(names, data["files"]):
        if (not isinstance(row, dict) or row.get("file") != name
                or any(type(row.get(k)) is not int for k in ("bytes", "frames", "start_frame", "audio_packets"))
                or row["frames"] <= 0 or row["audio_packets"] < 0 or row["start_frame"] != frames
                or not isinstance(row.get("sha256"), str)):
            raise ValueError(f"Bad manifest entry or discontinuous frame range for {name}")
        frames += row["frames"]
        packets += row["audio_packets"]
        index[name] = row
    if (type(data.get("frames")) is not int or data["frames"] != frames
            or type(data.get("audio_packets")) is not int or data["audio_packets"] != packets):
        raise ValueError("Input manifest frame or audio packet totals do not match")
    return index


def _checksums(text, names):
    hashes = {}
    if text is None:
        return hashes
    for line in text.splitlines():
        if not line.strip():
            continue
        item = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](?:\./)?(part-[0-9]+\.mp4)", line)
        if not item or item[2] in hashes:
            raise ValueError("Invalid or duplicate entry in SHA256SUMS")
        hashes[item[2]] = item[1].lower()
    if hashes.keys() != set(names):
        raise ValueError("SHA256SUMS does not match the numbered parts")
    return hashes


def read_index(directory: Path, expected_parts=None) -> list[dict]:
    """Read only canonical basenames, never paths supplied by a manifest.

    Without a receipt, continuous numbering cannot detect a missing tail.
    Callers can pass the expected count to reject an incomplete upload.
    """
    try:
        directory = Path(directory)
        names = _discover(directory)
        if expected_parts is not None and (type(expected_parts) is not int or expected_parts != len(names)):
            raise ValueError(f"Expected {expected_parts} input parts, found {len(names)}")
        manifest = _manifest(_receipt(directory/"manifest.json"), names)
        hashes = _checksums(_receipt(directory/"SHA256SUMS"), names)
        result = []
        with progress("Verify input parts", len(names), unit="part") as bar:
            for name in names:
                row = manifest.get(name, {})
                path = directory/name
                size = path.stat().st_size
                if size == 0 or row.get("bytes", size) != size:
                    raise ValueError(f"Empty or incomplete input part {name}")
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if row.get("sha256", digest).lower() != digest or hashes.get(name, digest) != digest:
                    raise ValueError(f"Input SHA-256 mismatch for {name}")
                result.append(dict(file=name, bytes=size, sha256=digest, start_frame=row.get("start_frame"),
                                   frames=row.get("frames"), audio_packets=row.get("audio_packets")))
                bar.update(1)
        return result
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ValueError("Cannot read input parts or their manifests") from None
