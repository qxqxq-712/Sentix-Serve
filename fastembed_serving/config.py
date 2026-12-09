"""Configuration for FastEmbed-Serving ONNX inference gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ServingConfig:
    host: str = field(default_factory=lambda: os.getenv("FASTEMBED_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("FASTEMBED_PORT", "8081")))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("FASTEMBED_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
    )
    rerank_model: str = field(
        default_factory=lambda: os.getenv("FASTEMBED_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    )
    enable_reranker: bool = field(
        default_factory=lambda: os.getenv("FASTEMBED_ENABLE_RERANKER", "true").lower() == "true"
    )
    cache_dir: str = field(
        default_factory=lambda: os.getenv(
            "FASTEMBED_CACHE_PATH",
            str(Path(__file__).resolve().parent.parent / ".model_cache"),
        )
    )
    onnx_threads: int = field(
        default_factory=lambda: int(os.getenv("FASTEMBED_ONNX_THREADS", str(min(os.cpu_count() or 4, 8))))
    )
    batch_max_size: int = field(
        default_factory=lambda: int(os.getenv("FASTEMBED_BATCH_MAX_SIZE", "32"))
    )
    batch_max_wait_ms: float = field(
        default_factory=lambda: float(os.getenv("FASTEMBED_BATCH_MAX_WAIT_MS", "10.0"))
    )
    lru_cache_size: int = field(
        default_factory=lambda: int(os.getenv("FASTEMBED_LRU_CACHE_SIZE", "4096"))
    )
    api_key: str | None = field(default_factory=lambda: os.getenv("FASTEMBED_API_KEY") or None)


def get_config() -> ServingConfig:
    return ServingConfig()
