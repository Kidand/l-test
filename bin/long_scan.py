"""Resumable, local-only full-resolution grid pass. No decoded media goes to disk."""
from __future__ import annotations
import argparse
import base64
import concurrent.futures
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
import zlib

import cv2
import numpy as np
from kukkiri.block_grid import detect_luma
from kukkiri.detector import Detection
from kukkiri.streaming import routes_to_ltx

cv2.setNumThreads(1)
# Version 2 changes mask fusion, tracking and which classes enter the plan.
# Neither old masks nor already rendered segments are valid checkpoints.
VERSION = 2
MIN_SIDE = 0.09


def atomic(path, data):
    tmp = path.with_name(path.name + ".new")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save(path, obj):
    atomic(path, (json.dumps(obj, ensure_ascii=False) + "\n").encode())


def info(source):
    cmd = ["ffprobe", "-v", "quiet", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,nb_frames,start_time,r_frame_rate,avg_frame_rate,color_range,pix_fmt,color_space",
           "-of", "json", str(source)]
    s = json.loads(subprocess.check_output(cmd, stderr=subprocess.DEVNULL))["streams"][0]
    from fractions import Fraction
    rate = Fraction(s["avg_frame_rate"])
    if rate.denominator != 1 or Fraction(s["r_frame_rate"]) != rate or float(s.get("start_time", 0)):
        raise ValueError("This runner requires integer CFR starting at zero")
    stat = source.stat()
    return dict(version=VERSION, frames=int(s["nb_frames"]), width=s["width"], height=s["height"],
                fps=int(rate), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, full=s.get("color_range")=="pc",
                matrix=s.get("color_space", "unknown"), min_side=MIN_SIDE)


def pack(gray):
    h, w = gray.shape
    scale = (max(w,h) + 319)//320
    shape = (-(-w//scale), -(-h//scale))
    dets = []
    for mask, score, _ in detect_luma(gray):
        x,y,a,b = cv2.boundingRect(mask.view(np.uint8))
        m = cv2.resize(mask.astype(np.float32), shape, interpolation=cv2.INTER_AREA) >= 0.5
        if not m.any():
            continue
        bits = zlib.compress(np.packbits(m).tobytes(), level=1)
        dets.append([[x,y,x+a,y+b], score, base64.b64encode(bits).decode("ascii")])
    return dets


def unpack(dets, meta):
    h,w = meta["height"],meta["width"]
    div = (max(w,h)+319)//320
    rows,cols = -(-h//div), -(-w//div)
    result = []
    for box, score, b64 in dets:
        data = zlib.decompress(base64.b64decode(b64))
        mask = np.unpackbits(np.frombuffer(data,np.uint8),count=rows*cols).reshape(rows,cols).view(bool)
        result.append(Detection(tuple(box), score, label=0, mask=mask, fused=meta.get("detector") == "rf"))
    return result


def workload(records, meta):
    """Use the same tracker and seam logic as render. Count each (track, frame) once."""
    from window_plan import build_plan

    hw = meta["height"], meta["width"]
    decoded = [(cut, unpack(dets, meta)) for cut, dets in records]
    jobs = build_plan(decoded, hw, meta["min_side"])
    spans = {}
    windows = work = 0
    for _, track, span, _ in jobs:
        spans[track.track_id] = track
        if routes_to_ltx(track, span, meta["min_side"], hw[0]):
            windows += 1
            work += len(span)
    active = np.zeros(len(records), dtype=np.int32)
    ltx = set()
    tracks = []
    for tid, tr in sorted(spans.items()):
        active[tr.start:tr.end + 1] += 1
        ltx.update(tr.ltx_frames)
        tracks.append(dict(track_id=tid, start=tr.start, end=tr.end + 1,
                           detected=len(tr.seen), planned=tr.end + 1 - tr.start,
                           ltx=len(tr.ltx_frames)))
    restore = int(np.count_nonzero(active))
    return dict(frames=len(records), detected=sum(bool(d) for _, d in records), restore=restore,
                ltx=len(ltx), basic_only=restore-len(ltx), windows=windows, ltx_with_overlap=work,
                detected_regions=sum(len(d) for _, d in records), planned_regions=int(active.sum()),
                track_count=len(tracks), tracks=tracks, ltx_regions=sum(t["ltx"] for t in tracks),
                multi_region_frames=int(np.count_nonzero(active > 1)), max_regions=int(active.max(initial=0)))


def decode_scan(src,meta,a,b,hw,progress=None):
    h,w,fps = meta["height"],meta["width"],meta["fps"]
    cmd = ["ffmpeg","-nostdin","-v","error","-xerror","-threads","2","-filter_threads","1"]
    if hw:
        cmd += ["-hwaccel","videotoolbox"]
    # Seek by presentation time (accurate seek) on a verified CFR stream.
    cmd += ["-ss",f"{a/fps:.9f}","-noautorotate","-i",str(src),"-map","0:v:0","-an","-sn",
            "-frames:v",str(b-a),"-fps_mode","passthrough","-vf","extractplanes=y",
            "-pix_fmt","gray","-f","rawvideo","pipe:1"]
    lut = np.clip(np.rint((np.arange(256)-16)*255/219),0,255).astype(np.uint8)
    prev = None
    records = []
    gray = np.empty((h,w),np.uint8)
    view = memoryview(gray).cast("B")
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0) as p:
        try:
            for _ in range(b-a):
                n = 0
                while n < len(view):
                    got = p.stdout.readinto(view[n:])
                    if not got:
                        raise RuntimeError("Incomplete scan decode")
                    n += got
                if not meta["full"]:
                    cv2.LUT(gray,lut,dst=gray)
                tiny = cv2.resize(gray,(64,36),interpolation=cv2.INTER_AREA)
                hist = np.bincount((tiny>>4).ravel(),minlength=16)
                cut = prev is not None and np.abs(hist-prev).sum() > 0.60*tiny.size
                records.append([bool(cut),pack(gray)])
                prev = hist
                if progress is not None and len(records) % 32 == 0:
                    progress(len(records))
            if p.stdout.read(1) or p.wait():
                raise RuntimeError("Scan decoder failed")
        finally:
            if p.poll() is None:
                p.kill()
    return records


def scan_one(task,progress=None):
    source,meta,folder,a,b = task
    records = decode_scan(source,meta,a,b,False,progress=progress)
    row = dict(start=a,end=b,**workload(records,meta))
    stem = folder / f"{a:09d}"
    atomic(stem.with_suffix(".masks"),zlib.compress(json.dumps(records,separators=(",",":")).encode(),1))
    save(stem.with_suffix(".json"),row)
    return row


def read_masks(folder, row, meta):
    raw = zlib.decompress((folder/f"{row['start']:09d}.masks").read_bytes())
    records = json.loads(raw)
    if len(records) != row["frames"]:
        raise RuntimeError("Incorrect mask count")
    return [(cut,unpack(dets,meta)) for cut,dets in records]


def scan(source,work,seconds=30,workers=4):
    meta = dict(info(source),seconds=seconds)
    folder=work/"scan"
    folder.mkdir(parents=True,exist_ok=True)
    manifest = work/"source.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise RuntimeError("Input changed; refusing to combine different jobs")
    save(manifest,meta)
    n = meta["frames"]
    step = seconds*meta["fps"]
    rows,tasks = [],[]
    for a in range(0,n,step):
        b = min(n,a+step)
        path = folder/f"{a:09d}.json"
        if path.exists() and (path.with_suffix(".masks").exists() or (work/"done"/path.name).exists()):
            row=json.loads(path.read_text())
            if (row["start"],row["end"])!=(a,b):
                raise ValueError("Wrong scan checkpoint")
            rows.append(row)
        else:
            tasks.append((source,meta,folder,a,b))
    started=time.monotonic()
    resumed=sum(r["frames"] for r in rows)
    def status():
        counts={k:sum(r[k] for r in rows) for k in
                ("frames","detected","restore","ltx","basic_only","windows","ltx_with_overlap")}
        sec=time.monotonic()-started
        data=dict(total=n,segments=len(rows),**counts, fps=round((counts["frames"]-resumed)/max(.1,sec),2))
        save(work/"scan-status.json",data)
        return data
    status()
    if tasks:
        ctx=multiprocessing.get_context("spawn")
        from kukkiri.progress_ui import progress
        with progress("Grid scan", n, initial=resumed) as bar, \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=ctx) as pool:
            for future in concurrent.futures.as_completed([pool.submit(scan_one,t) for t in tasks]):
                row = future.result()
                rows.append(row)
                data = status()
                bar.set_postfix_str(f"segments={len(rows)}, LTX={data['ltx']}", refresh=False)
                bar.update(row["frames"])
    rows.sort(key=lambda r:r["start"])
    counts=status()
    if counts["frames"]!=n:
        raise RuntimeError("Incomplete scan")
    save(work/"plan.json",dict(meta=meta,totals=counts,parts=rows))
    return counts


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seconds",type=int,default=30)
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    with (args.work/"scan.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(scan(args.source,args.work,args.seconds,args.workers)))
