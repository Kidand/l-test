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


@dataclass(frozen=True)
class Task:
    segment: int
    window: Window
    previous: Window | None
    directory: Path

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

    def add(self, task):
        self.groups[task.bucket].append(task)
        self.count += 1

    def chain(self, segment, windows, directory):
        by_key, cached, paths = {}, set(), {}
        for w in windows:
            prior = by_key[w.previous] if w.previous is not None else None
            if w.key in by_key:
                raise RuntimeError("Duplicate LTX window key")
            by_key[w.key] = w
            task = Task(segment, w, prior, directory)
            paths[w.key] = task.output
            if prior is not None and prior.key not in cached:
                # Invalidate the descendant even if the next attempt pauses mid-chain.
                task.output.with_suffix(".sha256").unlink(missing_ok=True)
                predecessor = (segment, prior.key)
                if predecessor in self.next:
                    raise RuntimeError("Branching LTX history")
                self.next[predecessor] = task
            elif valid_window(task):
                cached.add(w.key)
            else:
                self.add(task)
        return paths, len(cached), sum(by_key[k].length for k in cached)

    def finish(self, task):
        child = self.next.pop(task.key, None)
        if child is not None:
            self.add(child)

    def take(self, limit, reserve=0):
        if not self.count:
            return []
        # Prefer long chains and full batches. Leave a job for each other idle GPU.
        slots = max(1, min(limit,self.count-reserve))
        bucket = max(self.groups, key=lambda k: (k[0],min(len(self.groups[k]),slots)))
        group = self.groups[bucket]
        batch = [group.popleft() for _ in range(min(slots,len(group)))]
        if not group:
            del self.groups[bucket]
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


def _prepare(src, meta, batch):
    from window_inputs import prepare_window
    return [prepare_window(src,meta,t.segment,t.window,t.previous,
                           t.path(t.previous) if t.previous is not None else None) for t in batch]


def gpu_loop(gpu, src, meta, options, inbox, events, stop):
    """Each GPU has one model, one in-flight batch and at most one CPU prefetch."""
    try:
        import h100
        h100.bind_worker(gpu, options, None)
        import torch
        torch.set_num_threads(1)
        from kukkiri.ltx import LtxRestorer
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Worker must see exactly one CUDA device")
        torch.cuda.set_device(0)
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        events.put(("bind", gpu, str(uuid) if uuid else None))
        model = None
        limit = options["batch_size"]

        def fetch():
            while not stop.is_set():
                try:
                    batch = inbox.get(timeout=0.25)
                except queue.Empty:
                    continue
                if batch is None:
                    return
                start = time.monotonic()
                inputs = _prepare(src,meta,batch)
                return batch,inputs,time.monotonic()-start

        with ThreadPoolExecutor(1) as loader:
            try:
                future = loader.submit(fetch)
                while not stop.is_set():
                    item = future.result()
                    if item is None:
                        return
                    batch,inputs,prepare_s = item
                    future = loader.submit(fetch)
                    if model is None:
                        start = time.monotonic()
                        model = LtxRestorer(h100.WEIGHTS/h100.MODEL,device="cuda",
                                            version=h100.MODEL, resident_blocks=None,
                                            strength=1.0,compile=options["compile"])
                        model.warm(96)
                        torch.cuda.synchronize()
                        events.put(("load",gpu,time.monotonic()-start))
                    start = time.monotonic()
                    outputs,sizes,limit = infer(model,inputs,limit,torch.OutOfMemoryError,torch.cuda.empty_cache)
                    torch.cuda.synchronize()
                    inference_s = time.monotonic()-start
                    start = time.monotonic()
                    for task,result in zip(batch,outputs,strict=True):
                        save_window(task,result)
                    events.put(("done",gpu,(inference_s,sizes,limit,prepare_s,time.monotonic()-start)))
                    del item,inputs,outputs,result
            finally:
                # A loader waiting for a message must not delay failure propagation.
                if not future.done() and not stop.is_set():
                    inbox.put(None)
    except BaseException:
        events.put(("error", gpu, traceback.format_exc()))


def _init_encoder(options, counters):
    import h100
    os.environ.update(CUDA_VISIBLE_DEVICES="", KUKKIRI_DEVICE="cpu",
                      LTEST_PROGRESS="off", TQDM_DISABLE="1", LTEST_CRF=str(options["crf"]))
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    h100.worker = SimpleNamespace(counters=counters,settings=options)


def _encode(index, task, paths):
    import h100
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
    src,meta = tasks[0][:2]
    ctx = mp.get_context("spawn")
    events,stop = ctx.Queue(),ctx.Event()
    counters = ctx.Array("q",len(tasks))
    children, inboxes, inflight = {}, {}, {}
    limits = {gpu:opts["batch_size"] for gpu in ids}
    ready = Ready()
    active, encoding = {}, {}
    cache = work/"windows"
    cache.mkdir(exist_ok=True,mode=0o700)
    max_active = max(len(ids)*opts["batch_size"]*2,opts["encoders"])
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
        with ProcessPoolExecutor(max_workers=opts["encoders"],mp_context=ctx,
                                  initializer=_init_encoder,initargs=(opts,counters)) as pool:
            while complete < len(tasks):
                paused = (work/"pause").exists()
                changed = False
                # Only active segments hold intermediate arrays. Unopened segments
                # retain just the compact scan checkpoint.
                while not paused and cursor<len(tasks) and len(active)<max_active:
                    task = tasks[cursor]
                    row = task[3]
                    segment = row["start"]
                    size = row["ltx_with_overlap"] * 512*512*3 + row["windows"]*4096
                    if active and bytes_active+size > max_bytes:
                        break
                    if size > max_bytes:
                        raise RuntimeError("A segment exceeds --window-cache-gib. Increase the budget and resume.")
                    directory = cache/f"{segment:09d}"
                    directory.mkdir(exist_ok=True,mode=0o700)
                    windows = _plan(task) if row["ltx"] else []
                    paths,hits,frames = ready.chain(segment,windows,directory)
                    cached += hits
                    windows_done += hits
                    active[segment] = SimpleNamespace(index=cursor,task=task,size=size,paths=paths,
                        remaining=len(windows)-hits,frames=frames,directory=directory,submitted=False)
                    bytes_active += size
                    cursor += 1

                if not paused:
                    idle = [gpu for gpu in ids if not inflight.get(gpu)]
                    for index,gpu in enumerate(idle):
                        if not ready.count:
                            break
                        launch(gpu,ready.take(limits[gpu],len(idle)-index-1))
                    # Do not reserve scarce chain heads behind busy devices at the tail.
                    for gpu in ids:
                        if ready.count < len(ids):
                            break
                        if len(inflight.get(gpu,()))==1:
                            launch(gpu,ready.take(limits[gpu]))
                    for segment,state in active.items():
                        if not state.remaining and not state.submitted:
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
                if not changed and not any(inflight.values()) and not encoding and not ready.count:
                    raise RuntimeError("Window scheduler has no runnable work")
                try:
                    kind,gpu,payload = events.get(timeout=0.15 if not changed else 0)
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
                        seconds,sizes,limit,prepare,write = payload
                        if limit < limits[gpu]:
                            print(f"GPU {gpu}: reduced batch size to {limit} after OOM, precision unchanged.",file=sys.stderr)
                            limits[gpu] = limit
                        frames = sum(t.window.length for t in batch)
                        stats.record(gpu,seconds=seconds,windows=len(batch),frames=frames,
                                     batches=len(sizes),batch_size=max(sizes),kind="ltx")
                        stats.record(gpu,seconds=prepare,kind="prepare")
                        stats.record(gpu,seconds=write,kind="write")
                        for task in batch:
                            ready.finish(task)
                            state = active[task.segment]
                            state.frames += task.window.length
                            state.remaining -= 1
                        windows_done += len(batch)
                # Frame progress reflects actual output writes. Window counts
                # let users see GPU progress before compositing a whole segment.
                tick({st.index:counters[st.index] for st in active.values()},changed,
                     dict(windows_done=windows_done,windows_total=windows_total,
                          cached_windows=cached,ready_windows=ready.count))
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
