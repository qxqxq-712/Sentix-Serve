"""Thread-safe LRU embedding cache with hit-rate observability."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class CacheStats:
    size: int
    capacity: int
    hits: int
    misses: int
    evictions: int
    hit_rate: float


class ThreadSafeLRUCache(Generic[T]):
    """Thread-safe LRU cache with optional TTL support for inference vectors."""

    def __init__(self, capacity: int = 4096, ttl_seconds: float | None = None) -> None:
        self._capacity = max(1, capacity)
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[T, float]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @staticmethod
    def make_key(namespace: str, text: str) -> str:
        digest = hashlib.sha256(f"{namespace}::{text}".encode("utf-8")).hexdigest()
        return digest

    def get(self, key: str) -> T | None:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self._misses += 1
                return None
            value, expires_at = item
            if expires_at > 0 and now > expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: str, value: T) -> None:
        expires_at = (time.monotonic() + self._ttl_seconds) if self._ttl_seconds else 0.0
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = (value, expires_at)
                return
            self._store[key] = (value, expires_at)
            while len(self._store) > self._capacity:
                self._store.popitem(last=False)
                self._evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            return CacheStats(
                size=len(self._store),
                capacity=self._capacity,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                hit_rate=round(hit_rate, 4),
            )
