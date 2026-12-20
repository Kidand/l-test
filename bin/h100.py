#!/usr/bin/env python3
"""Multi-GPU scanning, dependency-aware LTX batching and resumable encoding."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

BIN = Path(__file__).resolve().parent
ROOT = BIN.parent
sys.path[:0] = [str(BIN), str(ROOT)]
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(KUKKIRI_NVVIDEO="0", KUKKIRI_DEVICE="cuda", KUKKIRI_DETECTOR="v2",
                  KUKKIRI_FRAME_BUDGET_GB="1", KUKKIRI_PRIMARY_BATCH="1",
                  KUKKIRI_LTX_KITCHEN="0", KUKKIRI_STALL_S="3600", KUKKIRI_HEALTH_S="0",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
WEIGHTS = Path(os.getenv("KUKKIRI_WEIGHTS_ROOT", ROOT/"weights")).expanduser().resolve()
os.environ["KUKKIRI_WEIGHTS_ROOT"] = str(WEIGHTS)
MODEL = "ltx-v1.2"
from long_scan import VERSION, info, read_masks, save
from long_mux import verify_part, finalize, _validate
from progress_ui import progress, progress_enabled
from gpu_stats import GpuStats


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def probe(path):
    meta = info(path)
    probe_cmd = ["ffprobe", "-v", "error", "-show_entries",
                 "stream=codec_type,codec_name,pix_fmt:stream_side_data=rotation", "-of", "json", str(path)]
    streams = json.loads(subprocess.check_output(probe_cmd))["streams"]
    video = [s for s in streams if s["codec_type"] == "video"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    if len(video) != 1 or video[0]["pix_fmt"] != "yuv420p" or meta["full"] or any(
        s.get("rotation", 0) for s in video[0].get("side_data_list", [])):
        raise ValueError("Use a single, unrotated 8-bit limited-range yuv420p stream.")
    if len(audio) > 1 or any(s["codec_name"] != "aac" for s in audio):
        raise ValueError("Use a single AAC track or no audio.")
    if not meta["frames"] or min(meta["width"], meta["height"]) <= 0:
        raise ValueError("Missing frame count or dimensions.")
    # Accurate seeks require a continuous time base. Average FPS alone is insufficient.
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)])
    times = sorted(float(line.split(b",")[0]) for line in raw.splitlines() if line)
    if len(times) != meta["frames"] or any(abs(i / meta["fps"] - t) > 0.001 for i,t in enumerate(times)):
        raise ValueError("Use continuous integer constant frame rate with PTS starting at zero.")
    meta.pop("mtime_ns")
    return meta


def init_worker(ids, settings, counters):
    bind_worker(ids.get(timeout=60), settings, counters)


def bind_worker(gpu, settings, counters):
    global worker
    # Only the parent process writes progress, even with --progress on.
    os.environ.update(LTEST_PROGRESS="off", TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["LTEST_CRF"] = str(settings["crf"])
    os.environ["LTEST_X265_POOLS"] = str(settings.get("x265_pools", 2))
    os.environ["KUKKIRI_NATIVE_BF16"] = "1" if settings["precision"] == "bf16" else "0"
    os.environ["KUKKIRI_ASYNC_D2H"] = "1" if settings.get("cuda_overlap", True) else "0"
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    worker = SimpleNamespace(gpu=gpu, net=None, restorer=None, settings=settings, counters=counters)


def _do_task(index, fn, task):
    worker.index = index
    started = time.monotonic()
    result = fn(task)
    device_id = None
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        device_id = getattr(torch.cuda.get_device_properties(0),"uuid",None)
    return result, worker.gpu, str(device_id) if device_id else None, time.monotonic()-started


def _report_frames(done):
    # Absolute counters make repeated and out-of-order updates idempotent.
    worker.counters[worker.index] = done


def scan_part(task):
    src,meta,folder,start,end = task
    if worker.settings["detector"] == "grid":
        from long_scan import scan_one
        return scan_one(task, progress=_report_frames)
    from rf_scan import detector, scan_one
    if worker.net is None:
        worker.net = detector(meta)
    return scan_one(src,meta,folder,start,end,worker.net,progress=_report_frames)


def recheck_part(task):
    """Re-scan the encoded output, including frames without planned work."""
    from long_scan import decode_scan, unpack
    from residuals import analyze

    target, meta, folder, start, end = task
    # Preserve the first cut flag when assembling time ranges across segments.
    first = max(0, start-1)
    def report(count):
        _report_frames(max(0, count-(start-first)))

    if worker.settings["detector"] == "grid":
        records = decode_scan(target, meta, first, end, False, progress=report)
    else:
        from rf_scan import detector, segment
        if worker.net is None:
            worker.net = detector(meta)
        records = segment(target, meta, worker.net, first, end, progress=report)
    records = records[start-first:]
    if len(records) != end-start:
        raise RuntimeError("Incomplete recheck")
    row = analyze([(cut, unpack(dets, meta)) for cut, dets in records], meta, start)
    save(folder/f"{start:09d}.json", row)
    return row


def models(ltx, meta):
    import torch
    from kukkiri.weights import restorer_weights
    from kukkiri.restorer import VideoRestorer
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Each worker must see exactly one CUDA device.")
    torch.cuda.set_device(0)
    directory = WEIGHTS / MODEL
    if worker.restorer is None:
        worker.restorer = VideoRestorer(restorer_weights(directory),device="cuda",fp16=True,
                                        cuda_graph=False,trt_steps=False)
    if ltx and not hasattr(worker.restorer,"ltx"):
        from kukkiri.ltx import LtxRestorer
        worker.restorer.ltx = LtxRestorer(directory,device="cuda",version=MODEL,
            resident_blocks=None,strength=1.0,compile=worker.settings["compile"])
        worker.restorer.ltx_min_size = meta["min_side"]
    return worker.restorer


def plain(src, target, meta, row):
    """Pass unaffected frames through the same codec without BGR conversion or GPU inference."""
    fps = meta["fps"]
    matrix = "bt709" if meta["matrix"] == "bt709" else "unknown"
    cmd = ["ffmpeg","-nostdin","-nostats","-v","error","-xerror","-threads","2","-filter_threads","1",
           "-ss",f"{row['start']/fps:.9f}","-noautorotate","-i",str(src),"-map","0:v:0","-an","-sn",
           "-frames:v",str(row["frames"]),"-fps_mode","passthrough","-vf",
           f"format=yuv420p,setparams=colorspace={matrix}:color_primaries=unknown:color_trc=unknown",
           "-c:v","libx265","-preset","fast","-crf",os.environ["LTEST_CRF"],"-threads","2",
           "-x265-params",f"bframes=0:open-gop=0:repeat-headers=1:pools={os.environ['LTEST_X265_POOLS']}:frame-threads=2:log-level=error",
           "-bf","0","-g",str(4*fps),"-f","hevc",str(target)]
    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def render_part(task, window_paths=None):
    src,meta,work,row = task
    name = f"{row['start']:09d}"
    part = work/"parts"/(name+".hevc")
    receipt = work/"done"/(name+".json")
    start = time.monotonic()
    scratch = work/"tmp"/name
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    try:
        stage = scratch/"part.hevc"
        touched = 0
        replay = {}
        regions = dict(planned=0, blended=0, empty_alpha=0, missing=0, tracks=[])
        if row["restore"]:
            from kukkiri.remaster import RemasterConfig, _remaster_once
            ltx = bool(row["ltx"])
            cfg = RemasterConfig(ltx=ltx,version=MODEL,ltx_min_size=meta["min_side"],
                max_fps=0,codec="hevc",batch=1,grid_detector=worker.settings["detector"]=="grid")
            detector = SimpleNamespace(replay=read_masks(work/"scan",row,meta),trt=False)
            if window_paths is None:
                restorer = models(ltx,meta)
            else:
                # Only all-LTX jobs use this CPU path. Preserve the original
                # tracking, temporal blending, color matching and mask feather.
                from window_plan import ReplayLtx
                if meta["min_side"] or not ltx:
                    raise ValueError("Window replay requires all-LTX routing")
                restorer = SimpleNamespace(device="cpu",warm=lambda _:None,
                    ltx_min_size=0.0,ltx=ReplayLtx(window_paths))
            result = _remaster_once(src,stage,WEIGHTS/MODEL,config=cfg,scratch=scratch,
                progress=lambda event: _report_frames(event.frames_done),
                frame_range=(row["start"],row["end"]),part=True,input_matrix=meta["matrix"],
                cached_models=(detector,restorer))
            touched = result.frames_touched
            regions = result.region_stats
            replay = result.replay_timing
            if result.frames!=row["frames"] or touched!=row["restore"]:
                raise RuntimeError(f"Segment {name}: restored frame count differs from plan.")
            expected = {t["track_id"]: t["planned"] for t in row["tracks"]}
            actual = {t["track_id"]: t["planned"] for t in regions["tracks"]}
            if actual != expected or regions["planned"] != row["planned_regions"]:
                raise RuntimeError(f"Segment {name}: composited tracks differ from plan.")
            if regions["missing"]:
                raise RuntimeError(f"Segment {name}: missing {regions['missing']} region results.")
        else:
            plain(src,stage,meta,row)
        if not verify_part(stage,row["frames"]):
            raise RuntimeError(f"Segment {name}: invalid HEVC frame count or keyframe.")
        with stage.open("rb") as f:
            os.fsync(f.fileno())
        record = dict(start=row["start"],frames=row["frames"],restored=touched,region_stats=regions,replay_timing=replay,
                      bytes=stage.stat().st_size,
                      sha256=sha(stage),seconds=round(time.monotonic()-start,3))
        stage.replace(part)
        save(receipt,record)
        (work/"scan"/(name+".masks")).unlink(missing_ok=True)
        return record
    finally:
        shutil.rmtree(scratch,ignore_errors=True)


def gpu_ids(options):
    ids = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if ids == [""]:
        ids = list(map(str,range(options["gpus"])))
    ids = [x.strip() for x in ids[:options["gpus"]]]
    if len(set(ids))!=options["gpus"] or any(not x for x in ids):
        raise ValueError("Not enough unique CUDA_VISIBLE_DEVICES for --gpus")
    return ids


def cpu_budget():
    """Account for cpuset affinity as well as Linux cgroup v1/v2 CPU quotas."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    base = Path("/sys/fs/cgroup")
    try:
        quota, period = (base/"cpu.max").read_text().split()
        if quota != "max":
            cores = min(cores, int(quota)//int(period))
    except (OSError, ValueError, ZeroDivisionError):
        for folder in ("cpu", "cpu,cpuacct"):
            try:
                quota = int((base/folder/"cpu.cfs_quota_us").read_text())
                period = int((base/folder/"cpu.cfs_period_us").read_text())
                if quota > 0:
                    cores = min(cores, quota//period)
            except (OSError, ValueError, ZeroDivisionError):
                pass
    return max(1, cores)


def tune_workers(opts):
    """Size the independent decode and replay pools. An explicit count wins."""
    n = cpu_budget()
    cards = opts["gpus"]
    if not opts.get("input_workers"):
        opts["input_workers"] = 2 if n >= 8*cards else 1
    if not opts.get("segment_workers"):
        opts["segment_workers"] = min(12, 2*cards, max(1, n//12))
    if not opts.get("encoders"):
        cost = 4 + opts.get("x265_pools", 2) + opts.get("replay_threads", 2)
        opts["encoders"] = max(1, min(16, (n-2*cards*opts["input_workers"])//cost))


def dispatch(tasks, fn, options, work, record, tick=None):
    """Bind spawned workers before importing CUDA. Dispatch windows or whole segments."""
    if not tasks:
        return
    ids = gpu_ids(options)
    phase = {scan_part: "scan", recheck_part: "recheck"}.get(fn, "render")
    with GpuStats(ids,work/f"gpu-{phase}.json",phase) as stats:
        if (phase == "render" and options.get("scheduler") == "window"
                and any(t[3]["ltx"] for t in tasks)):
            from window_pool import schedule
            return schedule(tasks,options,work,record,tick,ids,stats)
        _dispatch_segments(tasks,fn,options,work,record,tick,ids,stats,phase)


def _dispatch_segments(tasks,fn,options,work,record,tick,ids,stats,phase):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for gpu in ids:
        q.put(gpu)
    counters = ctx.Array("q", len(tasks))
    iterator = enumerate(tasks)
    with futures.ProcessPoolExecutor(max_workers=min(len(ids),len(tasks)),mp_context=ctx,
            initializer=init_worker,initargs=(q,options,counters)) as pool:
        pending = {}
        while True:
            while len(pending)<len(ids) and not (work/"pause").exists():
                item = next(iterator,None)
                if item is None:
                    break
                index,task = item
                pending[pool.submit(_do_task,index,fn,task)] = index
            if not pending:
                break
            done,_ = futures.wait(pending,timeout=0.5,return_when=futures.FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                result,gpu,uuid,seconds = future.result()
                windows = tasks[index][3]["windows"] if phase=="render" else 0
                stats.record(gpu,uuid=uuid,kind=phase,seconds=seconds,segments=1,
                             windows=windows,frames=result["frames"],batches=windows,
                             batch_size=1 if windows else 0)
                record(result)
            if tick:
                tick({i:counters[i] for i in pending.values()}, bool(done))
    q.close()
    if (work/"pause").exists():
        raise SystemExit("Paused at verified segment boundaries. Repeat the same command to resume.")


def totals(rows):
    fields = ("frames","detected","restore","ltx","basic_only","windows","ltx_with_overlap",
              "detected_regions","planned_regions","ltx_regions","track_count","multi_region_frames")
    counts = {key:sum(r[key] for r in rows) for key in fields}
    counts["max_regions"] = max((r["max_regions"] for r in rows), default=0)
    return counts


def render_totals(rows):
    counts = {f"{field}_regions": sum(r.get("region_stats", {}).get(field, 0) for r in rows)
              for field in ("planned", "blended", "empty_alpha", "missing")}
    counts["restored"] = sum(row["restored"] for row in rows)
    return counts


PHASE_LABELS = {"join": "Join input", "scan": "Scan", "render": "Restore", "recheck": "Recheck"}


def track_phase(phase, work, meta, options, tasks, fn, completed):
    """The coordinator owns one bar. Only committed segments count on restart."""
    total = meta["frames"]
    initial = sum(row["frames"] for row in completed)
    n = len(completed) + len(tasks)
    lengths = [t[3]["frames"] if phase == "render" else t[4]-t[3] for t in tasks]
    start_time = time.monotonic()
    last_write = start_time
    shown = initial
    latest = {}
    with progress(PHASE_LABELS[phase], total, initial=initial) as bar:
        def tick(active, committed, window_stats=None):
            nonlocal shown, last_write
            saved = sum(row["frames"] for row in completed)
            # Keep the last frame pending until the segment is verified and saved.
            pending = sum(min(max(v, 0), lengths[i]-1) for i,v in active.items())
            count = max(shown, saved + pending)
            now = time.monotonic()
            if phase == "scan":
                stats = totals(completed)
                field, regions = "ltx", "planned_regions"
            elif phase == "render":
                stats = render_totals(completed)
                field, regions = "restored", "blended_regions"
            else:
                stats = {k: sum(r[k] for r in completed) for k in ("residual_frames", "region_hits")}
                field, regions = "residual_frames", "region_hits"
            postfix = f"seg={len(completed)}/{n}, {field}={stats[field]}, regions={stats[regions]}"
            if window_stats:
                latest.update(window_stats)
                # The per-card breakdown goes to render-timing.json instead
                # of repeating several KiB in every terminal status line.
                stats.update({k:v for k,v in window_stats.items() if k != "card_timings"})
                postfix += f", win={stats['windows_done']}/{stats['windows_total']}"
                postfix += f", ready={stats['ready_windows']}, prep={stats['preparing_segments']}, enc={stats['encoding_segments']}"
                if stats["cache_blocked"]:
                    postfix += ", cache full"
            bar.set_postfix_str(postfix, refresh=False)
            bar.update(count-shown)
            shown = count
            if committed or now-last_write >= 2:
                fps = (count-initial)/max(0.001,now-start_time)
                eta = 0 if count == total else max(1, round((total-count)/fps)) if fps else None
                percent = 100.0 if count == total else min(99.99, round(100*count/total,2))
                log(work, phase, len(completed), n, announce=committed,
                    frames_done=count, total_frames=total, percent=percent,
                    fps=round(fps,2), eta_s=eta, **stats)
                last_write = now
                if window_stats and not bar.disable:
                    bar.refresh()
        tick({}, True)
        try:
            dispatch(tasks, fn, options, work, completed.append, tick)
        finally:
            if latest:
                settings = ("input_workers","prefetch","encoders","replay_threads","x265_pools","batch_size",
                            "input_mode","segment_workers","cuda_overlap")
                save(work/"render-timing.json",dict(**latest,
                     settings={k:options.get(k) for k in settings},
                     external_cache=bool(options.get("window_cache_dir")),
                     elapsed_s=round(time.monotonic()-start_time,3),
                     committed_segments=len(completed),segments=n,
                     encoder_process_s=round(sum(t["seconds"] for t in completed),3)))


def scan(src, work, meta, opts):
    folder = work/"scan"
    step = meta["seconds"]*meta["fps"]
    rows,tasks = [],[]
    for a in range(0,meta["frames"],step):
        b = min(meta["frames"],a+step)
        receipt = folder/f"{a:09d}.json"
        committed = (work/"done"/receipt.name).exists()
        if committed and not receipt.exists():
            raise ValueError("Missing scan record for a committed segment. Use a new --job-name.")
        if receipt.exists() and (receipt.with_suffix(".masks").is_file() or committed):
            row = load(receipt)
            if (row["start"],row["end"])!=(a,b):
                raise ValueError("Bad scan checkpoint")
            rows.append(row)
        else:
            # A new scan can assign the same track ID to a different crop.
            # Invalidate all cached windows in this segment before re-scanning.
            stale = work/"windows"/receipt.stem
            if stale.is_symlink():
                raise ValueError("Refusing a linked window cache")
            if stale.is_dir():
                shutil.rmtree(stale)
            tasks.append((src,meta,folder,a,b))
    n = len(rows)+len(tasks)
    track_phase("scan", work, meta, opts, tasks, scan_part, rows)
    rows.sort(key=lambda r:r["start"])
    counts=totals(rows)
    if counts["frames"]!=meta["frames"]:
        raise RuntimeError("Missing frames in scan")
    save(work/"plan.json",dict(meta=meta,parts=rows,totals=counts))
    log(work,"scanned",n,n,**counts)
    return rows


def recheck(target, work, meta, options, digest):
    """Commit numeric receipts independently of rendering. Never mix two output files."""
    from residuals import write_report

    folder = work/"recheck"
    folder.mkdir(exist_ok=True)
    signature = dict(sha256=digest, version=meta["version"], detector=meta["detector"],
                     rf_tiles=meta.get("rf_tiles", False), seconds=meta["seconds"])
    marker = folder/"source.json"
    if marker.exists() and load(marker) != signature:
        raise ValueError("Recheck input changed. Use a new --job-name.")
    save(marker, signature)
    step = meta["seconds"]*meta["fps"]
    rows, tasks = [], []
    for a in range(0, meta["frames"], step):
        b = min(meta["frames"], a+step)
        receipt = folder/f"{a:09d}.json"
        if receipt.exists():
            row = load(receipt)
            if (row["start"], row["end"], row["frames"]) != (a, b, b-a):
                raise ValueError("Invalid recheck checkpoint")
            rows.append(row)
        else:
            tasks.append((target, meta, folder, a, b))
    track_phase("recheck", work, meta, options, tasks, recheck_part, rows)
    return write_report(rows, meta, work)


def log(work,phase,done,n,*,announce=True,**extra):
    data=dict(phase=phase,completed=done,segments=n,**extra)
    save(work/"status.json",data)
    if announce and not (phase in PHASE_LABELS and progress_enabled() and sys.stdout.isatty()):
        print(json.dumps(data),flush=True)


def running(work):
    """The scheduler holds the exclusive lock during each scan/render/run."""
    try:
        with (work/"lock").open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False
    return False


def watch(work):
    """Attach to a running job, including older segment-only status files."""
    path = work/"status.json"
    if not path.exists() and not running(work):
        raise SystemExit("No job found. Start the job before watching it.")
    bar = previous = None
    try:
        while True:
            active = running(work)
            data = load(path) if path.exists() else None
            if data and data != previous:
                phase = data["phase"]
                frames = "total_frames" in data
                count = data["frames_done"] if frames else data["completed"]
                total = data["total_frames"] if frames else data["segments"]
                if bar is not None and (phase != previous["phase"] or count < bar.n or total != bar.total):
                    # A fast job can advance to the next phase between two polls.
                    # Only mark a bar complete when that transition proves success.
                    finished = {"join": ("scan", "scanned", "render", "mux", "split", "recheck", "complete"),
                                "scan": ("scanned", "render", "mux", "split", "recheck", "complete"),
                                "render": ("mux", "split", "recheck", "complete"),
                                "recheck": ("complete",)}
                    if phase in finished[previous["phase"]]:
                        bar.set_postfix_str("", refresh=False)
                        bar.update(bar.total - bar.n)
                    bar.close()
                    bar = None
                if phase in PHASE_LABELS and progress_enabled():
                    if bar is None:
                        unit = "part" if phase == "join" else ("frame" if frames else "seg")
                        bar = progress(PHASE_LABELS[phase], total, initial=count, unit=unit)
                    detail = f"seg={data['completed']}/{data['segments']}"
                    for key in ("blended_regions", "planned_regions", "region_hits"):
                        if key in data:
                            detail += f", {key}={data[key]}"
                            break
                    if "windows_total" in data:
                        detail += f", win={data['windows_done']}/{data['windows_total']}"
                    if data.get("fps"):
                        detail += f", avg={data['fps']:.2f} fps"
                    if data.get("eta_s") is not None:
                        detail += f", ETA={bar.format_interval(data['eta_s'])}"
                    bar.set_postfix_str(detail, refresh=False)
                    bar.update(count-bar.n)
                    bar.refresh()
                else:
                    print(json.dumps(data),flush=True)
                previous = data
            if not active:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if bar is not None:
            bar.close()


def render(src, work, meta, options, rows, target):
    tasks,parts,verified = [],[],[]
    for row in rows:
        name=f"{row['start']:09d}"
        part=work/"parts"/(name+".hevc")
        parts.append(part)
        receipt=work/"done"/(name+".json")
        if receipt.exists():
            data=load(receipt)
            if not part.is_file() or data["sha256"]!=sha(part) or data["frames"]!=row["frames"]:
                raise RuntimeError(f"Corrupt checkpoint: {name}. Use a new job directory.")
            verified.append(data)
            (work/"scan"/(name+".masks")).unlink(missing_ok=True)
            # Resume after a crash between committing the receipt and cleanup.
            stale = work/"windows"/name
            if stale.is_dir() and not stale.is_symlink():
                shutil.rmtree(stale)
        else:
            tasks.append((src,meta,work,row))
    # Long LTX tracks first. A persistent process reuses the model on each card.
    tasks.sort(key=lambda t:(t[3]["ltx_with_overlap"],t[3]["restore"]), reverse=True)
    track_phase("render", work, meta, options, tasks, render_part, verified)
    if len(verified)!=len(parts) or sum(r["frames"] for r in verified)!=meta["frames"]:
        raise RuntimeError("Incomplete render")
    counts = render_totals(verified)
    save(work/"regions.json", dict(fps=meta["fps"], totals=counts, parts=[
        dict(start=r["start"], frames=r["frames"], seconds=r["seconds"],
             replay_timing=r.get("replay_timing",{}), **r["region_stats"])
        for r in sorted(verified, key=lambda r: r["start"])]))
    if counts["empty_alpha_regions"]:
        print(f"Warning: {counts['empty_alpha_regions']} empty region masks. See {work/'regions.json'}",
              file=sys.stderr, flush=True)
    log(work,"mux",len(rows),len(rows),**counts)
    save(work/"publishing.json",{"target":target.name})
    finalize(parts,src,target,meta["fps"],meta["frames"],meta["width"],meta["height"])


def preflight(args):
    # Run before the expensive scan. Keep the coordinator free of CUDA contexts.
    if args.action == "scan" and args.detector == "grid":
        return
    from kukkiri.weights import missing
    if missing(WEIGHTS / MODEL, MODEL):
        raise FileNotFoundError("Run bash scripts/download-models.sh first")
    if args.precision == "bf16" and args.action != "scan":
        subprocess.run([sys.executable, str(ROOT/"scripts/fetch_bf16.py"), "--verify-only"], check=True)
    count = int(subprocess.check_output([sys.executable, "-c",
                                        "import torch; print(torch.cuda.device_count())"]))
    if args.gpus > count:
        raise RuntimeError(f"Requested {args.gpus} GPUs but found only {count}.")


def run(args):
    src=args.input.resolve()
    name = args.job_name if args.job_name is not None else args.input.stem
    if not name.strip(". ") or Path(name).name != name or "\\" in name:
        raise ValueError("Use a single non-empty file stem for --job-name")
    work=ROOT/"work"/name
    target=ROOT/"output"/(name+".mp4")
    downloads=ROOT/"output"/(name+"-parts")
    if args.action=="status":
        if args.watch:
            watch(work)
            return
        for filename in ("status.json","plan.json","regions.json","residuals.json","render-timing.json"):
            if (work/filename).exists():
                row=load(work/filename)
                print(json.dumps(row.get("totals",row)))
        if (work/"pause").exists():
            print("Pause requested")
        for phase in ("scan","render","recheck"):
            path=work/f"gpu-{phase}.json"
            if path.exists():
                snapshot=load(path)
                print(f"{phase} GPU statistics ({snapshot['state']}, {snapshot['elapsed_s']:.1f}s):")
                for gpu,r in snapshot["cards"].items():
                    ltx = r["by_kind"].get("ltx", {})
                    def value(key):
                        return "N/A" if r.get(key) is None else f"{r[key]:.1f}"
                    print(f"  GPU {gpu} util%={value('util_pct')} avg%={value('util_avg_pct')} "
                          f"peak_MiB={value('memory_peak_mib')} task={r['task_seconds']:.1f}s "
                          f"LTX={ltx.get('task_seconds',0):.1f}s windows={r['windows']} "
                          f"batches={r['batches']} mean_batch={value('mean_batch_size')}"
                          f" active%={value('active_util_avg_pct')} duty%={value('ltx_duty_pct')}"
                          f" input_wait={value('prepare_wait_s')}s queue_wait={value('queue_wait_s')}s"
                          f" since_LTX={value('tail_s')}s")
        return
    if args.action=="pause":
        if not work.is_dir():
            raise ValueError("No such job")
        (work/"pause").touch()
        print("Requested pause after the current batch.")
        return
    directory = src.is_dir()
    expected = getattr(args, "expected_parts", None)
    if not directory and expected is not None:
        raise ValueError("--expected-parts requires a directory input")
    if src==target.resolve() or not (directory or src.is_file()):
        raise ValueError("Use a source file or directory distinct from the output.")
    work.mkdir(parents=True,exist_ok=True)
    with (work/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (work/"pause").unlink(missing_ok=True)
        signal.signal(signal.SIGINT,lambda *_:(work/"pause").touch())
        for p in (work/"scan",work/"done",work/"parts",work/"tmp",target.parent):
            p.mkdir(exist_ok=True,parents=True)
        manifest=work/"source.json"
        prior=load(manifest) if manifest.exists() else None
        scan_settings=dict(seconds=args.seconds,min_side=args.ltx_min_size/100,
                           detector=args.detector, rf_tiles=args.detector=="rf" and args.rf_tiles)
        mismatch=f"Input, scan version or settings changed. Use a new --job-name (e.g. {name}-v2)."
        if prior and (prior.get("version") != VERSION or directory != ("input_parts" in prior) or
                      any(prior.get(k) != v for k,v in scan_settings.items())):
            raise ValueError(mismatch)
        published = work/"publishing.json"
        if target.exists() and not published.is_file():
            raise FileExistsError("Output exists, refusing to overwrite.")
        reuse = directory and target.exists() and load(published).get("sha256")
        if reuse:
            # After a verified split, rechecking the MP4 or repairing missing
            # downloads needs no second copy of the complete source.
            from input_parts import check_inputs
            rows, joined = check_inputs(src, work, expected)
            if (not prior or not joined or joined["sha256"] != prior["sha256"]
                    or len(rows) != prior["input_parts"] or sha(target) != reuse):
                raise ValueError("Published job changed. Use a new --job-name.")
            meta = prior
        elif directory:
            from input_parts import prepare

            # The scheduler, decoder, tracker and muxer all see one source.
            # Numbered upload boundaries never initiate new model processes.
            log(work,"index",0,expected or 0)
            src = prepare(src, work, expected, notify=lambda i,n: log(work,"join",i,n))
            joined = load(work/"input-parts.json")
            meta = dict(probe(src), sha256=joined["sha256"], input_parts=len(joined["files"]), **scan_settings)
            if meta["frames"] != joined["frames"]:
                raise RuntimeError("Joined source has an unexpected frame count")
            if (work/"pause").exists():
                raise SystemExit("Paused after joining input. Repeat the command to resume.")
        else:
            meta = dict(probe(src),sha256=sha(src),**scan_settings)
        if prior is not None and prior!=meta:
            raise ValueError(mismatch)
        save(manifest,meta)
        opts=vars(args).copy()
        if opts["scheduler"] == "auto":
            opts["scheduler"] = "window" if not meta["min_side"] and args.precision=="bf16" else "segment"
        tune_workers(opts)
        settings=dict(model=MODEL,precision=args.precision,crf=args.crf,compile=args.compile)
        cfg=work/"render.json"
        if args.action!="scan" and cfg.exists() and load(cfg)!=settings:
            raise ValueError("Do not mix render settings. Use a new --job-name.")
        if not target.exists():
            preflight(args)
            if args.action=="render":
                if not (work/"plan.json").is_file():
                    raise ValueError("Run scan first.")
                rows=load(work/"plan.json")["parts"]
            else:
                rows=scan(src,work,meta,opts)
            if args.action=="scan":
                return
            if not any(r["restore"] for r in rows):
                raise RuntimeError("No eligible regions found. No output was generated.")
            save(cfg,settings)
            render(src,work,meta,opts,rows,target)
        elif args.action=="scan":
            print(json.dumps(load(work/"plan.json")["totals"]))
            return
        elif not reuse:
            _validate(src,target,meta["fps"],meta["frames"],meta["width"],meta["height"])
        plan=load(work/"plan.json")
        for row in plan["parts"]:
            (work/"parts"/f"{row['start']:09d}.hevc").unlink(missing_ok=True)
        from split_downloads import split_downloads
        n=len(plan["parts"])
        log(work,"split",n,n)
        manifest=split_downloads(target,downloads,args.part_mb)
        split=load(manifest)
        print(target,manifest,sep="\n",flush=True)
        counts = load(work/"regions.json")["totals"]
        if directory:
            save(published, dict(target=target.name, sha256=split["source_sha256"]))
            (work/"input.mp4").unlink(missing_ok=True)
            counts["input_parts"] = meta["input_parts"]
        if args.recheck:
            checked = recheck(target, work, meta, opts, split["source_sha256"])
            counts.update({k:checked[k] for k in ("residual_frames","continuous_frames","interval_count")})
            print(work/"residuals.csv",flush=True)
        log(work,"complete",n,n,mp4_parts=len(split["parts"]),rechecked=args.recheck,**counts)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["run","scan","render","pause","status"])
    p.add_argument("input",type=Path,help="One MP4 or a directory of contiguous part-0001.mp4, part-0002.mp4, ...")
    p.add_argument("--expected-parts",type=int,help="Require this many numbered inputs before starting a directory job.")
    p.add_argument("--job-name",help="Override the work and output stem to keep prior jobs separate.")
    p.add_argument("--gpus",type=int,default=8,help="Number of visible GPUs, one worker per GPU")
    p.add_argument("--scheduler",choices=["auto","window","segment"],default="auto",
                   help="Auto uses windows for all-LTX BF16, segments for mixed or INT8 jobs.")
    p.add_argument("--batch-size",type=int,default=2,help="Maximum same-shape windows per GPU batch (1..8)")
    p.add_argument("--encoders",type=int,default=0,help="CPU replay and x265 processes (0 = auto by CPU quota)")
    p.add_argument("--input-workers",type=int,default=0,help="Concurrent FFmpeg inputs per GPU (0 = auto)")
    p.add_argument("--input-mode",choices=["auto","segment","window"],default="auto",
                   help="Auto decodes dense segments once on fast scratch. Window decodes on demand.")
    p.add_argument("--segment-workers",type=int,default=0,
                   help="CPU processes preparing complete segments (0 = auto, up to 12)")
    p.add_argument("--cuda-overlap",action=argparse.BooleanOptionalAction,default=True,
                   help="Overlap pinned CPU/GPU transfers with BF16 window inference")
    p.add_argument("--prefetch",type=int,default=3,help="Max outstanding batches per GPU including current inference")
    p.add_argument("--replay-threads",type=int,default=2,help="Concurrent CPU compositors per encoder")
    p.add_argument("--x265-pools",type=int,default=2,help="x265 worker threads per encoder")
    p.add_argument("--window-cache-dir",type=Path,help="Optional absolute path to private fast scratch for video and windows")
    p.add_argument("--window-cache-gib",type=int,default=24,help="Limit active lossless LTX window files")
    p.add_argument("--seconds",type=int,default=30)
    p.add_argument("--precision",choices=["bf16","int8"],default="bf16",
                   help="bf16: native non-distilled LTX-2.5 Dev. int8: original Kiyo checkpoint.")
    p.add_argument("--compile",action="store_true")
    p.add_argument("--detector",choices=["rf","grid"],default="rf")
    p.add_argument("--rf-tiles", action=argparse.BooleanOptionalAction, default=True,
                   help="Supplement the full-frame RF scan with four overlapping tiles.")
    p.add_argument("--recheck", action=argparse.BooleanOptionalAction, default=True,
                   help="Scan the final MP4 and report suspected residuals after splitting.")
    p.add_argument("--ltx-min-size",type=float,default=0,
                   help="Box side as a percentage of frame height. 0 routes every eligible track to LTX.")
    p.add_argument("--part-mb",type=float,default=100)
    p.add_argument("--crf",type=int,default=16)
    p.add_argument("--progress",choices=["auto","on","off"],
                   help="tqdm on stderr (default: LTEST_PROGRESS or auto for a terminal)")
    p.add_argument("--watch",action="store_true",help="Follow a background job with status --watch")
    a=p.parse_args()
    if a.expected_parts is not None and a.expected_parts < 1:
        p.error("--expected-parts must be positive")
    if a.scheduler=="window" and (a.ltx_min_size or a.precision!="bf16"):
        p.error("--scheduler window requires --precision bf16 --ltx-min-size 0")
    if not (1<=a.batch_size<=8 and 0<=a.encoders<=32 and a.window_cache_gib>=1):
        p.error("Expected --batch-size 1..8, --encoders 0..32 and --window-cache-gib >=1")
    if not (0<=a.input_workers<=8 and 1<=a.prefetch<=8 and 1<=a.replay_threads<=8 and 1<=a.x265_pools<=16):
        p.error("Expected --input-workers 0..8, --prefetch 1..8, --replay-threads 1..8, --x265-pools 1..16")
    if not 0<=a.segment_workers<=32:
        p.error("Expected --segment-workers 0..32")
    if a.window_cache_dir is not None and not a.window_cache_dir.is_absolute():
        p.error("--window-cache-dir must be absolute")
    if a.watch and a.action!="status":
        p.error("--watch requires the status action")
    if a.progress is not None:
        os.environ["LTEST_PROGRESS"]=a.progress
    if not (1<=a.gpus<=128 and 1<=a.seconds<=300 and 0<=a.ltx_min_size<=100
            and 0.01<=a.part_mb<=10000 and 0<=a.crf<=51):
        p.error("Invalid GPU count, segment length, area, part size or CRF")
    run(a)
