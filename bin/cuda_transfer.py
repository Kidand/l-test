"""One asynchronous, lossless H2D transfer per prepared LTX batch."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock
import time

import numpy as np


@dataclass
class _Ticket:
    inputs: list
    ready: object = None
    storage: object = None


def _stage(inputs, torch, device):
    """Pack into one pinned allocation, including read-only or strided arrays."""
    arrays = [a for pair in inputs for a in pair if a is not None]
    if any(a.dtype != np.uint8 or a.ndim != 4 or a.shape[-1] != 3 or not a.size for a in arrays):
        raise ValueError("Expected nonempty THWC uint8 LTX inputs")
    size = sum(a.nbytes for a in arrays)
    host = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
    target = torch.empty(size, dtype=torch.uint8, device=device)
    data = host.numpy()
    pos = 0

    def pack(array):
        nonlocal pos
        if array is None:
            return None
        start = pos
        pos += array.nbytes
        np.copyto(data[start:pos].reshape(array.shape), array, casting="no")
        return target[start:pos].view(array.shape)

    views = [(pack(crops), pack(lead)) for crops, lead in inputs]
    return host, target, views


class Transfer:
    """A single producer submits batches, the GPU thread consumes the tickets.

    The scheduler bounds the number of tickets. Stop submitting before closing
    the context. Only the transfer stream is drained during teardown.
    """

    def __init__(self, device="cuda", enabled=True):
        import torch

        self._device = torch.device(device)
        self._stream = None
        self._pending = deque()
        self._lock = Lock()
        self._closed = False
        self._failed = False
        self._batches = self._bytes = self._fallbacks = 0
        self._enqueue = 0.
        if enabled and self._device.type == "cuda" and torch.cuda.is_available():
            try:
                self._stream = torch.cuda.Stream(device=self._device)
                self._device = self._stream.device
            except torch.OutOfMemoryError:
                self._failed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if not self._closed and self._stream is not None:
            self._stream.synchronize()
            self._pending.clear()
        self._closed = True

    def stats(self):
        """Cumulative work for this GPU. Enqueue time includes the CPU staging copy."""
        with self._lock:
            return dict(h2d_batches=self._batches, h2d_bytes=self._bytes,
                        h2d_fallbacks=self._fallbacks, h2d_enqueue_s=round(self._enqueue, 6),
                        h2d_enabled=self._stream is not None and not self._failed)

    def submit(self, inputs):
        import torch

        if self._closed:
            raise RuntimeError("Input transfer is closed")
        if not inputs:
            return _Ticket(inputs)
        while self._pending and self._pending[0][0].query():
            self._pending.popleft()
        if self._stream is None or self._failed:
            if self._failed:
                with self._lock:
                    self._fallbacks += 1
            return _Ticket(inputs)
        start = time.monotonic()
        with torch.cuda.stream(self._stream):
            try:
                host, target, views = _stage(inputs, torch, self._device)
            except (RuntimeError, MemoryError) as exc:
                # A failed prefetch allocation should not force smaller model
                # batches. Preserve the original per-window upload on this GPU.
                if not (isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or
                        any(s in str(exc).lower() for s in ("out of memory", "cannot allocate memory",
                                                            "pin_memory allocator", "pinned memory"))):
                    raise
                with self._lock:
                    self._failed = True
                    self._fallbacks += 1
                return _Ticket(inputs)
            ready = torch.cuda.Event()
            target.copy_(host, non_blocking=True)
            ready.record(self._stream)
        # Retain the source until the copy is complete, even if take() is
        # called immediately or a pending ticket is discarded during pause.
        self._pending.append((ready, host))
        with self._lock:
            self._batches += 1
            self._bytes += host.numel()
            self._enqueue += time.monotonic() - start
        return _Ticket(views, ready, target)

    def take(self, ticket):
        if ticket.ready is not None:
            import torch

            consumer = torch.cuda.current_stream(self._device)
            # Wait only for this batch. Later transfers can overlap inference.
            consumer.wait_event(ticket.ready)
            ticket.storage.record_stream(consumer)
        return ticket.inputs
