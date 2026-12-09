"""AsyncIO Dynamic Micro-Batcher for high-throughput ONNX Runtime inference."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

I = TypeVar("I")
O = TypeVar("O")


@dataclass
class _PendingRequest(Generic[I, O]):
    items: list[I]
    future: asyncio.Future[list[O]]


class DynamicMicroBatcher(Generic[I, O]):
    """Coalesces concurrent inference requests into optimal ONNX micro-batches.

    When multiple async requests arrive within `max_wait_ms`, they are merged into
    a single vectorized ONNX call (up to `max_batch_size` items) and fanned back
    out to each caller's Future with exact index alignment.
    """

    def __init__(
        self,
        worker_fn: Callable[[list[I]], list[O]],
        max_batch_size: int = 32,
        max_wait_ms: float = 10.0,
        on_batch_executed: Callable[[int], None] | None = None,
    ) -> None:
        self._worker_fn = worker_fn
        self._max_batch_size = max(1, max_batch_size)
        self._max_wait_sec = max(0.001, max_wait_ms / 1000.0)
        self._on_batch_executed = on_batch_executed
        self._queue: asyncio.Queue[_PendingRequest[I, O]] | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._queue = asyncio.Queue()
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="fastembed-micro-batcher")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def submit(self, items: list[I]) -> list[O]:
        if not items:
            return []
        if not self._running or self._queue is None:
            # Fallback if called outside an active lifecycle loop
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, self._worker_fn, items)
            if self._on_batch_executed:
                self._on_batch_executed(len(items))
            return result

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[list[O]] = loop.create_future()
        await self._queue.put(_PendingRequest(items=items, future=fut))
        return await fut

    async def _loop(self) -> None:
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        while self._running:
            first = await self._queue.get()
            batch_reqs: list[_PendingRequest[I, O]] = [first]
            total_items = len(first.items)
            deadline = loop.time() + self._max_wait_sec

            while total_items < self._max_batch_size:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
                batch_reqs.append(nxt)
                total_items += len(nxt.items)

            flat_items: list[I] = []
            slices: list[tuple[int, int]] = []
            offset = 0
            for req in batch_reqs:
                end = offset + len(req.items)
                slices.append((offset, end))
                flat_items.extend(req.items)
                offset = end

            try:
                outputs = await loop.run_in_executor(None, self._worker_fn, flat_items)
                if self._on_batch_executed:
                    self._on_batch_executed(len(flat_items))
                for req, (start, end) in zip(batch_reqs, slices, strict=True):
                    if not req.future.done():
                        req.future.set_result(outputs[start:end])
            except Exception as exc:
                for req in batch_reqs:
                    if not req.future.done():
                        req.future.set_exception(exc)
