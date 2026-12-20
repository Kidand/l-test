"""Coordinate-free residual detector reports. Frame ranges are [start, end).

Only frames with detections count. A review interval is uninterrupted detector
activity within a shot, possibly involving several tracks. Track IDs are local
to each independently scanned segment. Detections can include false positives.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

from kukkiri.tracker import GappedTracker
from long_scan import atomic, save


def _timecode(frame, fps):
    seconds, ms = divmod(round(frame * 1000 / fps), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


def _interval(start, end, fps, region_hits, multi_region_frames, max_regions, peak_score):
    return dict(kind="isolated" if end == start + 1 else "continuous",
                start=start, end=end, start_time=_timecode(start, fps),
                end_time=_timecode(end, fps), frames=end - start,
                region_hits=region_hits, multi_region_frames=multi_region_frames,
                max_regions=max_regions, peak_score=round(float(peak_score), 6))


def _counts(intervals):
    frames = sum(i["frames"] for i in intervals)
    single = sum(i["frames"] == 1 for i in intervals)
    return dict(residual_frames=frames, continuous_frames=frames - single,
                isolated_frames=single, interval_count=len(intervals),
                region_hits=sum(i["region_hits"] for i in intervals),
                multi_region_frames=sum(i["multi_region_frames"] for i in intervals),
                max_regions=max((i["max_regions"] for i in intervals), default=0))


def analyze(records, meta, start):
    """Summarize one segment of unpacked detections, retaining even weak singletons."""
    tracker = GappedTracker(min_length=1)
    tracks = []
    counts = [0] * len(records)
    fps = meta["fps"]

    def close(closed):
        for tr in closed:
            # tr.boxes also contains interpolation. Only tr.seen is evidence.
            for frame in tr.seen:
                counts[frame] += 1
            seen = len(tr.seen)
            tracks.append(dict(segment_start=start, track_id=tr.track_id,
                               start=start + tr.start, end=start + tr.end + 1,
                               observed_frames=seen, gap_frames=tr.end - tr.start + 1 - seen,
                               mean_score=round(float(tr.score) / seen, 6)))

    for frame, (cut, detections) in enumerate(records):
        if cut:
            close(tracker.finish())
        close(tracker.push(frame, detections))
    close(tracker.finish())
    tracks.sort(key=lambda tr: tr["track_id"])

    intervals = []
    i = 0
    while i < len(counts):
        if not counts[i]:
            i += 1
            continue
        j = i + 1
        while j < len(counts) and counts[j] and not records[j][0]:
            j += 1
        hits = counts[i:j]
        peak = max(d.score for k in range(i, j) for d in records[k][1])
        intervals.append(_interval(start + i, start + j, fps, sum(hits),
                                   sum(n > 1 for n in hits), max(hits), peak))
        i = j
    return dict(start=start, end=start + len(records), frames=len(records),
                first_cut=bool(records and records[0][0]), tracks=tracks,
                track_count=len(tracks), intervals=intervals, **_counts(intervals))


def write_report(rows, meta, folder):
    """Combine unordered receipts. Never infer track identity across GPU segments."""
    intervals, tracks = [], []
    cursor = 0
    fps = meta["fps"]
    for row in sorted(rows, key=lambda r: r["start"]):
        if row["start"] != cursor or row["frames"] <= 0 or row["end"] != cursor + row["frames"]:
            raise ValueError("Residual scan segments must cover the video exactly once")
        tracks.extend(row["tracks"])
        for item in row["intervals"]:
            # Only the first hit of the new segment may continue the last interval.
            if (intervals and intervals[-1]["end"] == cursor == item["start"]
                    and not row["first_cut"]):
                prev = intervals.pop()
                item = _interval(prev["start"], item["end"], fps,
                                 prev["region_hits"] + item["region_hits"],
                                 prev["multi_region_frames"] + item["multi_region_frames"],
                                 max(prev["max_regions"], item["max_regions"]),
                                 max(prev["peak_score"], item["peak_score"]))
            intervals.append(item)
        cursor = row["end"]
    if cursor != meta["frames"]:
        raise ValueError("Incomplete residual scan")

    totals = dict(frames=cursor, track_count=len(tracks), **_counts(intervals))
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=["kind", "start_time", "end_time", "start", "end",
                                             "frames", "region_hits", "multi_region_frames",
                                             "max_regions", "peak_score"])
    writer.writeheader()
    writer.writerows(intervals)
    atomic(folder / "residuals.csv", buf.getvalue().encode("utf-8"))
    save(folder / "residuals.json", dict(fps=fps, end_exclusive=True, totals=totals,
                                         intervals=intervals, tracks=tracks))
    return totals
