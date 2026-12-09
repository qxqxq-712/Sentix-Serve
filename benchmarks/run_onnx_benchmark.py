"""Standalone real ONNX Runtime benchmark for FastEmbed-Serving."""

from __future__ import annotations

import asyncio
import json

from fastembed_serving.config import get_config
from fastembed_serving.engine import FastEmbedInferenceEngine


async def main() -> None:
    cfg = get_config()
    cfg.enable_reranker = False
    engine = FastEmbedInferenceEngine(cfg)
    print(f"[Benchmark] Loading ONNX model: {cfg.embedding_model} ...")
    await engine.startup()
    try:
        report = await engine.run_live_benchmark(num_texts=32, concurrency=8)
        print("\n=== FastEmbed-Serving Real ONNX Benchmark ===")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        await engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
