"""Bounded dependency-aware LTX window scheduling. IPC carries descriptors, never frames."""
from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import gc
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import signal
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np

from long_scan import atomic, read_masks
from kukkiri.geometry import pad_len
from window_plan import Window, build_plan, ltx_windows
from window_scratch import WindowScratch


@dataclass(frozen=True)
class Task:
    segment: int
    window: Window
    previous: Window | None
    directory: Path
    decode_rect: tuple | None = None
    input_dir: Path | None = None

    def path(self, window):
        return self.directory / f"{window.track_id}-{window.start}.npy"

    @property
    def key(self):
        return self.segment, self.window.key

    @property
    def output(self):
        return self.path(self.window)

    @property
    def bucket(self):
        # The VAE already pads each input independently to 8k+1. No extra
        # frames are added for grouping, and the decoder trims each item.
        return pad_len(self.window.length), self.previous is not None


def save_window(task, result):
    if result.shape != (task.window.length,512,512,3) or result.dtype != np.uint8:
        raise ValueError("Unexpected LTX result layout")
    result = np.ascontiguousarray(result)
    path = task.output
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.save(out, result, allow_pickle=False)
    tmp.replace(path)
    atomic(path.with_suffix(".sha256"), hashlib.sha256(result).digest())


def valid_window(task):
    path = task.output
    try:
        digest = path.with_suffix(".sha256").read_bytes()
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        return (data.shape == (task.window.length,512,512,3) and data.dtype == np.uint8
                and data.flags.c_contiguous and hashlib.sha256(data).digest() == digest)
    except (OSError, ValueError, EOFError):
        return False


class Ready:
    """Only chain heads can be dispatched. Successors unlock after durable publication."""
    def __init__(self):
        self.groups = defaultdict(deque)
        self.next = {}
        self.count = 0
        self.order = {}
        self.preferred = {}

    def add(self, task):
        self.order.setdefault(task.segment, len(self.order))
        self.groups[task.segment, task.bucket].append(task)
        self.count += 1

    @staticmethod
    def checkpoints(segment, windows, directory):
        """Validate each stored output once before deciding which inputs to decode."""
        cached = set()
        if directory.is_dir() and any(directory.iterdir()):
            for w in windows:
                task = Task(segment, w, None, directory)
                if w.previous is not None and w.previous not in cached:
                    task.output.with_suffix(".sha256").unlink(missing_ok=True)
                elif valid_window(task):
                    cached.add(w.key)
        return cached

    def chain(self, segment, windows, directory, cached=None, input_dir=None):
        from window_inputs import chain_rects
        by_key, paths = {}, {}
        rects = {} if input_dir is not None else chain_rects(windows)
        if cached is None:
            cached = self.checkpoints(segment, windows, directory)
        for w in windows:
            prior = by_key[w.previous] if w.previous is not None else None
            if w.key in by_key:
                raise RuntimeError("Duplicate LTX window key")
            by_key[w.key] = w
            task = Task(segment, w, prior, directory, rects.get(w.key), input_dir)
            paths[w.key] = task.output
            if prior is not None and prior.key not in cached:
                predecessor = (segment, prior.key)
                if predecessor in self.next:
                    raise RuntimeError("Branching LTX history")
                self.next[predecessor] = task
            elif w.key not in cached:
                self.add(task)
        return paths, len(cached), sum(by_key[k].length for k in cached)

    def finish(self, task, gpu=None):
        child = self.next.pop(task.key, None)
        if child is not None:
            if gpu is not None and task.decode_rect is not None:
                self.preferred[child.key] = gpu
            # Dispatch a newly available continuation before unrelated work
            # in this bucket while its FFmpeg reader is likely still warm.
            self.groups[child.segment, child.bucket].appendleft(child)
            self.count += 1

    def take(self, limit, reserve=0, gpu=None):
        if not self.count:
            return []
        slots = max(1, min(limit,self.count-reserve))
        def priority(key):
            segment, (length, _) = key
            task = self.groups[key][0]
            local = gpu is not None and self.preferred.get(task.key) == gpu
            return (self.order[segment] // limit, not local, -length, key[1][1],
                    -len(self.groups[key]), self.order[segment])

        # Start with the oldest ready segment, then fill from other segments
        # with exactly the same padded temporal shape and lead layout.
        _, bucket = min(self.groups, key=priority)
        matching = sorted((k for k in self.groups if k[1] == bucket), key=priority)
        batch = []
        for key in matching:
            group = self.groups[key]
            while group and len(batch) < slots:
                task = group.popleft()
                self.preferred.pop(task.key, None)
                batch.append(task)
            if not group:
                del self.groups[key]
            if len(batch) == slots:
                break
        self.count -= len(batch)
        return batch


def infer(model, inputs, limit, oom, release):
    """Retry a smaller batch only on OOM. Never modify precision, resolution or steps."""
    results, sizes = [], []
    while len(results) < len(inputs):
        chunk = inputs[len(results):len(results)+limit]
        crops, leads = zip(*chunk)
        try:
            outputs = model.restore_batch(crops, leads)
        except oom:
            if len(chunk) == 1:
                raise
            limit = max(1,len(chunk)//2)
        else:
            if len(outputs) != len(chunk):
                raise RuntimeError("Missing batch results")
            sizes.append(len(outputs))
            results.extend(outputs)
            continue
        # Only clear the allocator after the exception traceback releases the batch.
        gc.collect()
        release()
    return results, sizes, limit


def _prepare(src, meta, task, readers):
    from window_inputs import prepare_window
    started = time.monotonic()
    if task.input_dir is not None:
        from segment_inputs import load_prepared
        result = load_prepared(task)
    else:
        result = prepare_window(src, meta, task.segment, task.window, task.previous,
                                task.path(task.previous) if task.previous is not None else None,
                                decoder_pool=readers, decode_rect=task.decode_rect)
    return result, started, time.monotonic()


def _upload(items, transfer):
    values = [f.result() for f in items]
    ticket = transfer.submit([v[0] for v in values])
    return ticket, max(v[2] for v in values) - min(v[1] for v in values)


def _publish(events, gpu, batch, outputs, timing):
    """Report a batch only after its durable files exist. Writers run in FIFO order."""
    try:
        start = time.monotonic()
        for task, result in zip(batch, outputs, strict=True):
            save_window(task, result)
        events.put(("done", gpu, (*timing[:-1], time.monotonic()-start, timing[-1])))
    except BaseException:
        events.put(("error", gpu, traceback.format_exc()))


def _feed(inbox, stop, pool, readers, prepared, transfers, transfer):
    """Only the coordinator grants queue slots. Submit each window independently."""
    try:
        while not stop.is_set():
            try:
                batch = inbox.get(timeout=0.25)
            except queue.Empty:
                continue
            if batch is None:
                break
            items = [pool.submit(_prepare, readers.src, readers.meta, task, readers) for task in batch]
            prepared.put((batch, transfers.submit(_upload, items, transfer)))
    finally:
        prepared.put(None)


def gpu_loop(gpu, src, meta, options, inbox, events, stop):
    """One BF16 model and a bounded parallel decode pipeline per GPU."""
    try:
        import h100
        h100.bind_worker(gpu, options, None)
        import torch
        torch.set_num_threads(1)
        from kukkiri.ltx import LtxRestorer
        from window_inputs import DecoderPool
        from cuda_transfer import Transfer
        overlap = options.get("cuda_overlap", True)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Worker must see exactly one CUDA device")
        torch.cuda.set_device(0)
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        events.put(("bind", gpu, str(uuid) if uuid else None))
        limit = options["batch_size"]
        workers = options.get("input_workers", 2)
        prepared = queue.Queue()
        capacity = max(workers, min(6,limit*options.get("prefetch",3)))
        with DecoderPool(src, meta, capacity=capacity) as readers, Transfer(enabled=overlap) as transfer, \
                ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(1) as writes, \
                ThreadPoolExecutor(1) as transfers, ThreadPoolExecutor(1) as feeder:
            feed = feeder.submit(_feed, inbox, stop, pool, readers, prepared, transfers, transfer)
            try:
                # The first input can decode while the model loads and warms.
                start = time.monotonic()
                model = LtxRestorer(h100.WEIGHTS/h100.MODEL,device="cuda",
                                    version=h100.MODEL, resident_blocks=None,
                                    strength=1.0,compile=options["compile"])
                model.warm(96)
                torch.cuda.synchronize()
                events.put(("load",gpu,time.monotonic()-start))
                while not stop.is_set():
                    start = time.monotonic()
                    item = prepared.get()
                    if item is None:
                        feed.result()
                        return
                    batch, pending = item
                    wait = time.monotonic()
                    queue_wait = wait-start
                    ticket, prepare_s = pending.result()
                    inputs = transfer.take(ticket)
                    del pending, item, ticket
                    start = time.monotonic()
                    outputs,sizes,limit = infer(model,inputs,limit,torch.OutOfMemoryError,torch.cuda.empty_cache)
                    if not getattr(model, "outputs_ready", False):
                        torch.cuda.synchronize()
                    inference_s = time.monotonic()-start
                    profile = model.profile() if hasattr(model, "profile") else {}
                    detail = dict(started_at=start, queue_wait=queue_wait, prepare_wait=start-wait,
                                  hits=readers.hits, misses=readers.misses,
                                  transfers=transfer.stats(), profile=profile)
                    timing = (inference_s,sizes,limit,prepare_s,detail)
                    writes.submit(_publish, events, gpu, batch, outputs, timing)
                    del batch,inputs,outputs
            finally:
                if not feed.done():
                    inbox.put(None)
    except BaseException:
        events.put(("error", gpu, traceback.format_exc()))


def _init_encoder(options, counters):
    import h100
    os.environ.update(CUDA_VISIBLE_DEVICES="", KUKKIRI_DEVICE="cpu",
                      LTEST_PROGRESS="off", TQDM_DISABLE="1", LTEST_CRF=str(options["crf"]))
    os.environ["LTEST_REPLAY_THREADS"] = str(options.get("replay_threads", 2))
    os.environ["LTEST_X265_POOLS"] = str(options.get("x265_pools", 2))
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    h100.worker = SimpleNamespace(counters=counters,settings=options)


def _encode(index, task, paths):
    import h100
    import torch
    torch.set_num_threads(1)
    h100.worker.index = index
    return h100.render_part(task, paths)


def _plan(task):
    _,meta,work,row = task
    hw = meta["height"],meta["width"]
    records = read_masks(work/"scan",row,meta)
    jobs = build_plan(records,hw,meta["min_side"])
    windows = ltx_windows(jobs,hw,meta["min_side"])
    if len(windows) != row["windows"] or sum(w.length for w in windows)!=row["ltx_with_overlap"]:
        raise RuntimeError("Scan and LTX window plan differ")
    return windows


def _init_inputs():
    # CPU-only processes must never acquire a CUDA context.
    os.environ.update(CUDA_VISIBLE_DEVICES="", KUKKIRI_DEVICE="cpu", LTEST_PROGRESS="off")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import torch
    torch.set_num_threads(1)


def dense_input(windows, mode, external):
    """Estimate seek cost conservatively. Sparse segments can skip most of the timeline."""
    if not windows or mode == "window":
        return False
    if mode == "segment":
        return True
    if not external or len(windows) < 3:
        return False
    span = max(w.end for w in windows) - min(w.start for w in windows) + 1
    return span <= sum(w.length for w in windows) + 48 * (len(windows)-1)


def _load_plan(task, scratch):
    row = task[3]
    segment = row["start"]
    directory = scratch.directory(segment)
    if directory.is_symlink():
        raise ValueError("Refusing a linked window cache")
    directory.mkdir(exist_ok=True,mode=0o700)
    windows = _plan(task) if row["ltx"] else []
    cached = Ready.checkpoints(segment, windows, directory)
    return directory, windows, cached


def schedule(tasks, opts, work, record, tick, ids, stats, *, loop=gpu_loop, encoder=_encode):
    """Dynamic window work queue with bounded scratch space and parallel CPU replay."""
    src, meta = tasks[0][:2]
    with WindowScratch(src, meta, work, opts) as scratch, \
            tempfile.TemporaryDirectory(dir=scratch.root or scratch.legacy, prefix=".inputs-") as inputs:
        local = [(scratch.source, *t[1:]) for t in tasks]
        return _schedule(local, opts, work, record, tick, ids, stats, scratch, Path(inputs), loop, encoder)


def _schedule(tasks, opts, work, record, tick, ids, stats, scratch, inputs, loop, encoder):
    from segment_inputs import segment_bytes, prepare_segment
    src,meta = tasks[0][:2]
    ctx = mp.get_context("spawn")
    events,stop = ctx.Queue(),ctx.Event()
    counters = ctx.Array("q",len(tasks))
    children, inboxes, inflight = {}, {}, {}
    limits = {gpu:opts["batch_size"] for gpu in ids}
    ready = Ready()
    active, encoding, planning = {}, {}, {}
    depth = opts.get("prefetch", 3)
    max_active = len(ids)*opts["batch_size"]*depth + opts["encoders"]*2
    decoder_counts = {}
    card_timings = {}
    mode = opts.get("input_mode", "auto")
    preparers = opts.get("segment_workers") or max(1, len(ids))
    preparing = {}
    inputs_stats = dict(prepared_segments=0, prepared_windows=0, segment_decode_frames=0,
                        segment_window_frames=0, segment_prepare_s=0., input_budget_fallbacks=0)
    cache_stall = 0.
    last_tick = time.monotonic()
    waiting_cache = False
    max_bytes = opts["window_cache_gib"] * (1 << 30)
    bytes_active = cursor = complete = windows_done = cached = 0
    windows_total = sum(t[3]["windows"] for t in tasks)
    seeded = False
    early_heads = 0

    def startup(gpu):
        if gpu not in children:
            inboxes[gpu] = ctx.Queue()
            inflight[gpu] = deque()
            proc = ctx.Process(target=loop,args=(gpu,src,meta,opts,inboxes[gpu],events,stop))
            proc.start()
            children[gpu] = proc

    def launch(gpu, batch):
        nonlocal seeded
        seeded = True
        startup(gpu)
        inflight[gpu].append(batch)
        inboxes[gpu].put(batch)

    def activate(st):
        nonlocal cached, windows_done
        paths,hits,_ = ready.chain(st.segment, st.windows, st.directory, st.cached, st.input_dir)
        cached += hits
        windows_done += hits
        st.paths = paths
        st.remaining = len(st.windows)-hits
        st.submitted = False
        active[st.segment] = st

    try:
        with ThreadPoolExecutor(2, thread_name_prefix="plan") as planners, \
                ProcessPoolExecutor(max_workers=preparers,mp_context=ctx,initializer=_init_inputs) as builders, \
                ProcessPoolExecutor(max_workers=opts["encoders"],mp_context=ctx,
                                    initializer=_init_encoder,initargs=(opts,counters)) as pool:
            while complete < len(tasks):
                paused = (work/"pause").exists()
                changed = False
                # Plan ahead without blocking dispatch or completed GPU events.
                # Reserve bytes before planning and keep them charged until
                # the encoder commits its verified segment and deletes the cache.
                limited = False
                while (not paused and cursor<len(tasks) and len(planning)<4
                       and len(preparing)+len(planning)<preparers+2
                       and len(active)+len(planning)+len(preparing)<max_active):
                    task = tasks[cursor]
                    row = task[3]
                    size = row["ltx_with_overlap"] * 512*512*3 + row["windows"]*4096
                    if size > max_bytes:
                        raise RuntimeError("A segment exceeds --window-cache-gib. Increase the budget and resume.")
                    if bytes_active+size > max_bytes:
                        limited = True
                        break
                    future = planners.submit(_load_plan, task, scratch)
                    planning[cursor] = (future, size)
                    bytes_active += size
                    cursor += 1

                for index, (future, size) in list(planning.items()):
                    if paused or not future.done():
                        continue
                    del planning[index]
                    task = tasks[index]
                    segment = task[3]["start"]
                    directory, windows, hits = future.result()
                    st = SimpleNamespace(index=index, task=task, segment=segment, size=size,
                                         directory=directory, input_dir=None, input_size=0,
                                         windows=windows, cached=hits)
                    missing = [w for w in windows if w.key not in hits]
                    if dense_input(missing, mode, scratch.root is not None):
                        extra = segment_bytes(missing)
                        if bytes_active + extra <= max_bytes:
                            st.input_size = extra
                            st.input_dir = inputs/f"{segment:09d}"
                            st.input_dir.mkdir(mode=0o700)
                            bytes_active += extra
                            future = builders.submit(prepare_segment,src,meta,segment,missing,st.input_dir)
                            preparing[future] = st
                            # Overlap loading with the first segment decodes.
                            # Count only independent, uncached chain heads.
                            if not seeded and early_heads < len(ids):
                                early_heads += sum(w.previous is None or w.previous in hits for w in missing)
                                for gpu in ids[:early_heads]:
                                    startup(gpu)
                            continue
                        # Keep the same geometry, sampling and precision when
                        # there is room for outputs but not the input cache.
                        inputs_stats["input_budget_fallbacks"] += 1
                    activate(st)

                for future, st in list(preparing.items()):
                    if not future.done():
                        continue
                    data = future.result()
                    del preparing[future]
                    inputs_stats["prepared_segments"] += 1
                    inputs_stats["prepared_windows"] += data["windows"]
                    inputs_stats["segment_decode_frames"] += data["decoded_frames"]
                    inputs_stats["segment_window_frames"] += data["window_frames"]
                    inputs_stats["segment_prepare_s"] += data["seconds"]
                    activate(st)

                # Seed one full batch per device if the initial plans are
                # small. Never wait for dependent windows or for free bytes.
                seeding = (not seeded and ready.count < sum(limits.values())
                           and (planning or preparing or (cursor < len(tasks) and not limited and len(active) < max_active)))
                if not paused and not seeding:
                    # Feed idle devices before reserving extra decode slots.
                    for level in range(depth):
                        eligible = [gpu for gpu in ids if len(inflight.get(gpu, ())) == level]
                        for index,gpu in enumerate(eligible):
                            if not ready.count or (level and ready.count < len(ids)):
                                break
                            launch(gpu,ready.take(limits[gpu],len(eligible)-index-1,gpu))
                    for segment,state in active.items():
                        if not state.remaining and not state.submitted and len(encoding)<opts["encoders"]:
                            state.submitted = True
                            encoding[pool.submit(encoder,state.index,state.task,state.paths)] = segment

                for f in list(encoding):
                    if not f.done():
                        continue
                    result = f.result()
                    state = active.pop(encoding.pop(f))
                    record(result)
                    bytes_active -= state.size
                    shutil.rmtree(state.directory)
                    complete += 1
                    changed = True
                if paused and not encoding and not any(inflight.values()):
                    for future in preparing:
                        future.cancel()
                    raise SystemExit("Paused. Repeat the same command to resume saved windows.")
                if (not changed and not planning and not preparing and cursor == len(tasks) and not any(inflight.values())
                        and not encoding and not ready.count and not any(not st.remaining for st in active.values())):
                    raise RuntimeError("Window scheduler has no runnable work")
                try:
                    kind,gpu,payload = events.get(timeout=0 if changed else (0.02 if planning else 0.1))
                except queue.Empty:
                    for gpu,proc in children.items():
                        if proc.exitcode is not None:
                            raise RuntimeError(f"GPU {gpu} worker exited unexpectedly ({proc.exitcode})")
                else:
                    if kind=="error":
                        raise RuntimeError(f"GPU {gpu} worker failed:\n{payload}")
                    if kind=="bind":
                        stats.bind(gpu,payload)
                    elif kind=="load":
                        stats.record(gpu,seconds=payload,kind="load")
                    elif kind=="done":
                        batch = inflight[gpu].popleft()
                        seconds,sizes,limit,prepare,write,*details = payload
                        timing = details[0] if details else {}
                        if timing:
                            for key in ("prepare_wait", "queue_wait"):
                                stats.record(gpu,seconds=timing[key],kind=key)
                            decoder_counts[gpu] = timing["hits"], timing["misses"]
                            card_timings[gpu] = {**timing["transfers"], **timing["profile"]}
                            stats.profile(gpu, card_timings[gpu])
                        if limit < limits[gpu]:
                            print(f"GPU {gpu}: reduced batch size to {limit} after OOM, precision unchanged.",file=sys.stderr)
                            limits[gpu] = limit
                        frames = sum(t.window.length for t in batch)
                        stats.record(gpu,seconds=seconds,windows=len(batch),frames=frames,
                                     batches=len(sizes),batch_size=max(sizes),kind="ltx",
                                     started_at=timing.get("started_at"))
                        stats.record(gpu,seconds=prepare,kind="prepare")
                        stats.record(gpu,seconds=write,kind="write")
                        for task in batch:
                            ready.finish(task, gpu)
                            state = active[task.segment]
                            state.remaining -= 1
                            if not state.remaining and state.input_dir is not None:
                                # Only the durable inference results are needed for encoding.
                                shutil.rmtree(state.input_dir)
                                bytes_active -= state.input_size
                                state.input_dir = None
                        windows_done += len(batch)
                # Frame progress reflects actual output writes. Window counts
                # let users see GPU progress before compositing a whole segment.
                now = time.monotonic()
                if waiting_cache:
                    cache_stall += now-last_tick
                last_tick = now
                waiting_cache = limited and not ready.count and not planning and not preparing and not any(inflight.values())
                tick({st.index:counters[st.index] for st in active.values()},changed,
                     dict(windows_done=windows_done,windows_total=windows_total,
                          cached_windows=cached,ready_windows=ready.count,
                          inflight_batches=sum(map(len,inflight.values())), active_segments=len(active),
                          encoding_segments=len(encoding), planning_segments=len(planning),
                          preparing_segments=len(preparing), **inputs_stats,
                          transfer_fallbacks=sum(r["h2d_fallbacks"] for r in card_timings.values()),
                          card_timings=card_timings.copy(),
                          queued_for_encoding=sum(not st.remaining and not st.submitted for st in active.values()),
                          cache_reserved_gib=round(bytes_active/(1<<30),3), cache_limit_gib=opts["window_cache_gib"],
                          cache_blocked=waiting_cache, cache_wait_s=round(cache_stall,2),
                          decoder_hits=sum(x[0] for x in decoder_counts.values()),
                          decoder_starts=sum(x[1] for x in decoder_counts.values())))
    finally:
        stop.set()
        for inbox in inboxes.values():
            inbox.put(None)
        for proc in children.values():
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        for inbox in inboxes.values():
            inbox.close()
        events.close()
