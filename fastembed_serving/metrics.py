"""Real-time observability metrics & Prometheus text exporter."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class EndpointMetric:
    requests: int = 0
    errors: int = 0
    total_items: int = 0
    latencies_ms: deque[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.latencies_ms is None:
            self.latencies_ms = deque(maxlen=2000)


class MetricsCollector:
    """Collects per-endpoint latency percentiles, throughput, and batching efficiency."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._started_at = time.time()
        self._endpoints: dict[str, EndpointMetric] = {}
        self._batch_sizes: deque[int] = deque(maxlen=1000)
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=50)

    def record_request(
        self,
        endpoint: str,
        latency_ms: float,
        items: int = 1,
        error: bool = False,
        cache_hits: int = 0,
    ) -> None:
        with self._lock:
            metric = self._endpoints.setdefault(endpoint, EndpointMetric())
            metric.requests += 1
            metric.total_items += items
            if error:
                metric.errors += 1
            metric.latencies_ms.append(latency_ms)
            self._recent_events.append(
                {
                    "ts": round(time.time(), 3),
                    "endpoint": endpoint,
                    "latency_ms": round(latency_ms, 3),
                    "items": items,
                    "cache_hits": cache_hits,
                    "error": error,
                }
            )

    def record_batch(self, batch_size: int) -> None:
        with self._lock:
            self._batch_sizes.append(batch_size)

    @staticmethod
    def _percentile(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
        return round(ordered[idx], 3)

    def snapshot(self, cache_stats: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            uptime = max(0.001, time.time() - self._started_at)
            all_latencies: list[float] = []
            total_requests = 0
            total_items = 0
            total_errors = 0
            per_endpoint: dict[str, Any] = {}

            for name, m in self._endpoints.items():
                lats = list(m.latencies_ms)
                all_latencies.extend(lats)
                total_requests += m.requests
                total_items += m.total_items
                total_errors += m.errors
                per_endpoint[name] = {
                    "requests": m.requests,
                    "errors": m.errors,
                    "total_items": m.total_items,
                    "avg_ms": round(sum(lats) / len(lats), 3) if lats else 0.0,
                    "p50_ms": self._percentile(lats, 50),
                    "p95_ms": self._percentile(lats, 95),
                    "p99_ms": self._percentile(lats, 99),
                }

            batch_list = list(self._batch_sizes)
            avg_batch = round(sum(batch_list) / len(batch_list), 2) if batch_list else 0.0

            return {
                "uptime_seconds": round(uptime, 1),
                "total_requests": total_requests,
                "total_items_processed": total_items,
                "total_errors": total_errors,
                "throughput_items_per_sec": round(total_items / uptime, 2),
                "latency_ms": {
                    "avg": round(sum(all_latencies) / len(all_latencies), 3) if all_latencies else 0.0,
                    "p50": self._percentile(all_latencies, 50),
                    "p95": self._percentile(all_latencies, 95),
                    "p99": self._percentile(all_latencies, 99),
                },
                "dynamic_batching": {
                    "batches_executed": len(batch_list),
                    "avg_batch_size": avg_batch,
                    "max_batch_observed": max(batch_list) if batch_list else 0,
                },
                "cache": cache_stats or {},
                "endpoints": per_endpoint,
                "recent_events": list(self._recent_events)[-15:],
            }

    def export_prometheus(self, cache_stats: dict[str, Any] | None = None) -> str:
        snap = self.snapshot(cache_stats=cache_stats)
        lines = [
            "# HELP fastembed_uptime_seconds Process uptime in seconds",
            "# TYPE fastembed_uptime_seconds gauge",
            f"fastembed_uptime_seconds {snap['uptime_seconds']}",
            "# HELP fastembed_requests_total Total inference requests handled",
            "# TYPE fastembed_requests_total counter",
            f"fastembed_requests_total {snap['total_requests']}",
            "# HELP fastembed_items_total Total text items processed by ONNX engine",
            "# TYPE fastembed_items_total counter",
            f"fastembed_items_total {snap['total_items_processed']}",
            "# HELP fastembed_latency_p95_ms Global P95 latency in milliseconds",
            "# TYPE fastembed_latency_p95_ms gauge",
            f"fastembed_latency_p95_ms {snap['latency_ms']['p95']}",
            "# HELP fastembed_dynamic_batch_avg_size Average micro-batch size",
            "# TYPE fastembed_dynamic_batch_avg_size gauge",
            f"fastembed_dynamic_batch_avg_size {snap['dynamic_batching']['avg_batch_size']}",
        ]
        if cache_stats:
            lines.extend(
                [
                    "# HELP fastembed_cache_hit_rate LRU vector cache hit rate",
                    "# TYPE fastembed_cache_hit_rate gauge",
                    f"fastembed_cache_hit_rate {cache_stats.get('hit_rate', 0.0)}",
                ]
            )
        for ep, data in snap["endpoints"].items():
            safe_ep = ep.replace('"', "")
            lines.append(f'fastembed_endpoint_requests_total{{endpoint="{safe_ep}"}} {data["requests"]}')
            lines.append(f'fastembed_endpoint_p95_ms{{endpoint="{safe_ep}"}} {data["p95_ms"]}')
        return "\n".join(lines) + "\n"
