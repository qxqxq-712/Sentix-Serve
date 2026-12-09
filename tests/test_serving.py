"""Unit & integration tests for FastEmbed-Serving secondary development modules."""

from __future__ import annotations

import asyncio

import pytest

from fastembed_serving.batcher import DynamicMicroBatcher
from fastembed_serving.cache import ThreadSafeLRUCache
from fastembed_serving.metrics import MetricsCollector


def test_lru_cache_eviction_and_hit_rate() -> None:
    cache: ThreadSafeLRUCache[list[float]] = ThreadSafeLRUCache(capacity=2)
    k1 = cache.make_key("m", "a")
    k2 = cache.make_key("m", "b")
    k3 = cache.make_key("m", "c")

    assert cache.get(k1) is None
    cache.put(k1, [1.0])
    cache.put(k2, [2.0])
    assert cache.get(k1) == [1.0]  # promotes k1
    cache.put(k3, [3.0])  # evicts k2
    assert cache.get(k2) is None
    assert cache.get(k1) == [1.0]
    assert cache.get(k3) == [3.0]
    st = cache.stats()
    assert st.evictions == 1
    assert st.hits == 3
    assert st.size == 2


@pytest.mark.asyncio
async def test_dynamic_micro_batcher_coalesces_concurrent_requests() -> None:
    batch_sizes: list[int] = []

    def fake_onnx_worker(items: list[str]) -> list[int]:
        return [len(x) for x in items]

    batcher = DynamicMicroBatcher[str, int](
        worker_fn=fake_onnx_worker,
        max_batch_size=16,
        max_wait_ms=25.0,
        on_batch_executed=batch_sizes.append,
    )
    await batcher.start()
    try:
        results = await asyncio.gather(
            batcher.submit(["hi"]),
            batcher.submit(["hello", "world"]),
            batcher.submit(["onnx"]),
        )
        assert results == [[2], [5, 5], [4]]
        assert sum(batch_sizes) == 4
        assert max(batch_sizes) >= 2
    finally:
        await batcher.stop()


def test_metrics_collector_percentiles_and_prometheus() -> None:
    m = MetricsCollector()
    for lat in [1.0, 2.0, 3.0, 4.0, 10.0]:
        m.record_request("/v1/embeddings", latency_ms=lat, items=2)
    m.record_batch(8)
    snap = m.snapshot(cache_stats={"hit_rate": 0.5})
    assert snap["total_requests"] == 5
    assert snap["total_items_processed"] == 10
    assert snap["latency_ms"]["p50"] == 3.0
    assert snap["latency_ms"]["p99"] == 10.0
    prom = m.export_prometheus(cache_stats={"hit_rate": 0.5})
    assert "fastembed_requests_total 5" in prom
    assert "fastembed_cache_hit_rate 0.5" in prom
