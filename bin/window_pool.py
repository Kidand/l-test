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
import time
import traceback
from types import SimpleNamespace

import numpy as np

from long_scan import atomic, read_masks
from window_plan import Window, build_plan, ltx_windows
from window_scratch import WindowScratch


@dataclass(frozen=True)
class Task:
    segment: int
    window: Window
    previous: Window | None
    directory: Path
    decode_rect: tuple | None = None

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
        # All canvases are 512 square and leads have a fixed length.
        return self.window.length, self.previous is not None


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

    def chain(self, segment, windows, directory):
        from window_inputs import chain_rects
        by_key, cached, paths = {}, set(), {}
        rects = chain_rects(windows)
        # Don't issue thousands of failing network filesystem lookups on a fresh job.
        resume = directory.exists() and any(directory.iterdir())
        for w in windows:
            prior = by_key[w.previous] if w.previous is not None else None
            if w.key in by_key:
                raise RuntimeError("Duplicate LTX window key")
            by_key[w.key] = w
            task = Task(segment, w, prior, directory, rects.get(w.key))
            paths[w.key] = task.output
            if prior is not None and prior.key not in cached:
                # Invalidate the descendant even if the next attempt pauses mid-chain.
                if resume:
                    task.output.with_suffix(".sha256").unlink(missing_ok=True)
                predecessor = (segment, prior.key)
                if predecessor in self.next:
                    raise RuntimeError("Branching LTX history")
                self.next[predecessor] = task
            elif resume and valid_window(task):
                cached.add(w.key)
            else:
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
        # with exactly the same temporal shape and lead layout.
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
    result = prepare_window(src, meta, task.segment, task.window, task.previous,
                            task.path(task.previous) if task.previous is not None else None,
                            decoder_pool=readers, decode_rect=task.decode_rect)
    return result, started, time.monotonic()


def _feed(inbox, stop, pool, readers, prepared):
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
            prepared.put((batch, items))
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
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Worker must see exactly one CUDA device")
        torch.cuda.set_device(0)
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        events.put(("bind", gpu, str(uuid) if uuid else None))
        limit = options["batch_size"]
        workers = options.get("input_workers", 2)
        prepared = queue.Queue()
        with DecoderPool(src, meta, capacity=max(workers,min(6,limit*options.get("prefetch",3)))) as readers, \
                ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(1) as feeder:
            feed = feeder.submit(_feed, inbox, stop, pool, readers, prepared)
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
                    inputs, first, last = [], float("inf"), 0.0
                    for future in pending:
                        value, began, ended = future.result()
                        inputs.append(value)
                        first, last = min(began,first), max(ended,last)
                    del pending, future, item, value
                    start = time.monotonic()
                    outputs,sizes,limit = infer(model,inputs,limit,torch.OutOfMemoryError,torch.cuda.empty_cache)
                    torch.cuda.synchronize()
                    inference_s = time.monotonic()-start
                    writing = time.monotonic()
                    for task,result in zip(batch,outputs,strict=True):
                        save_window(task,result)
                    detail = dict(started_at=start, queue_wait=queue_wait, prepare_wait=start-wait,
                                  hits=readers.hits, misses=readers.misses)
                    events.put(("done",gpu,(inference_s,sizes,limit,last-first,time.monotonic()-writing,detail)))
                    del batch,inputs,outputs,result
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


def schedule(tasks, opts, work, record, tick, ids, stats, *, loop=gpu_loop, encoder=_encode):
    """Dynamic window work queue with bounded scratch space and parallel CPU replay."""
    src, meta = tasks[0][:2]
    with WindowScratch(src, meta, work, opts) as scratch:
        local = [(scratch.source, *t[1:]) for t in tasks]
        return _schedule(local, opts, work, record, tick, ids, stats, scratch, loop, encoder)


def _schedule(tasks, opts, work, record, tick, ids, stats, scratch, loop, encoder):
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
    cache_stall = 0.
    last_tick = time.monotonic()
    waiting_cache = False
    max_bytes = opts["window_cache_gib"] * (1 << 30)
    bytes_active = cursor = complete = windows_done = cached = 0
    windows_total = sum(t[3]["windows"] for t in tasks)

    def launch(gpu, batch):
        if gpu not in children:
            inboxes[gpu] = ctx.Queue()
            inflight[gpu] = deque()
            proc = ctx.Process(target=loop,args=(gpu,src,meta,opts,inboxes[gpu],events,stop))
            proc.start()
            children[gpu] = proc
        inflight[gpu].append(batch)
        inboxes[gpu].put(batch)

    try:
        with ThreadPoolExecutor(2, thread_name_prefix="plan") as planners, \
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
                       and len(active)+len(planning)<max_active):
                    task = tasks[cursor]
                    row = task[3]
                    size = row["ltx_with_overlap"] * 512*512*3 + row["windows"]*4096
                    if size > max_bytes:
                        raise RuntimeError("A segment exceeds --window-cache-gib. Increase the budget and resume.")
                    if bytes_active+size > max_bytes:
                        limited = True
                        break
                    future = planners.submit(_plan, task) if row["ltx"] else None
                    planning[cursor] = (future, size)
                    bytes_active += size
                    cursor += 1

                for index, (future, size) in list(planning.items()):
                    if paused or (future and not future.done()):
                        continue
                    del planning[index]
                    task = tasks[index]
                    segment = task[3]["start"]
                    directory = scratch.directory(segment)
                    if directory.is_symlink():
                        raise ValueError("Refusing a linked window cache")
                    directory.mkdir(exist_ok=True,mode=0o700)
                    windows = future.result() if future else []
                    paths,hits,frames = ready.chain(segment,windows,directory)
                    cached += hits
                    windows_done += hits
                    active[segment] = SimpleNamespace(index=index,task=task,size=size,paths=paths,
                        remaining=len(windows)-hits,frames=frames,directory=directory,submitted=False)

                # Seed one full batch per device if the initial plans are
                # small. Never wait for dependent windows or for free bytes.
                seeding = (not children and ready.count < sum(limits.values())
                           and (planning or (cursor < len(tasks) and not limited and len(active) < max_active)))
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
                    raise SystemExit("Paused. Repeat the same command to resume saved windows.")
                if (not changed and not planning and cursor == len(tasks) and not any(inflight.values())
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
                            state.frames += task.window.length
                            state.remaining -= 1
                        windows_done += len(batch)
                # Frame progress reflects actual output writes. Window counts
                # let users see GPU progress before compositing a whole segment.
                now = time.monotonic()
                if waiting_cache:
                    cache_stall += now-last_tick
                last_tick = now
                waiting_cache = limited and not ready.count and not planning and not any(inflight.values())
                tick({st.index:counters[st.index] for st in active.values()},changed,
                     dict(windows_done=windows_done,windows_total=windows_total,
                          cached_windows=cached,ready_windows=ready.count,
                          inflight_batches=sum(map(len,inflight.values())), active_segments=len(active),
                          encoding_segments=len(encoding), planning_segments=len(planning),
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
