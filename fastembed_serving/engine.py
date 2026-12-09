"""Core ONNX inference engine wrapping qdrant/fastembed with batching, caching & zero-shot classification."""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import asdict
from typing import Any

import numpy as np

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from fastembed_serving.batcher import DynamicMicroBatcher
from fastembed_serving.cache import ThreadSafeLRUCache
from fastembed_serving.config import ServingConfig
from fastembed_serving.metrics import MetricsCollector

_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")

# Multi-prototype semantic anchors for Chinese e-commerce / review sentiment classification
_CN_SENTIMENT_PROTOTYPES: dict[str, list[str]] = {
    "positive": [
        "非常满意，质量很好，物流很快，性价比超高，强烈推荐购买",
        "使用体验极佳，做工精致，音质清晰，续航强大，超出预期",
        "客服态度热情专业，包装完好无损，物超所值，好评五星",
        "流畅好用，色彩还原准确，外观漂亮，非常值得入手",
    ],
    "negative": [
        "质量太差了，用了一天就坏了，完全不值这个价，严重避雷",
        "客服态度极其敷衍，售后推诿不处理，申请退款很麻烦，差评",
        "物流极慢，收到货有破损和瑕疵，卡顿断连严重，非常失望",
        "虚假宣传，和描述完全不符，做工粗糙有异味，后悔购买",
    ],
    "neutral": [
        "中规中矩，没有太大惊喜也没有明显问题，一般般勉强能用",
        "快递正常到达，商品符合基本描述，整体表现平平无奇",
        "优点和缺点各占一半，价格便宜要求不高，凑合着用吧",
    ],
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(scores: list[float], temperature: float = 0.07) -> list[float]:
    scaled = [s / temperature for s in scores]
    max_s = max(scaled)
    exps = [math.exp(s - max_s) for s in scaled]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


class FastEmbedInferenceEngine:
    """Production serving wrapper over upstream `fastembed` ONNX models."""

    def __init__(self, config: ServingConfig) -> None:
        self.config = config
        self.metrics = MetricsCollector()
        self.cache: ThreadSafeLRUCache[list[float]] = ThreadSafeLRUCache(
            capacity=config.lru_cache_size
        )
        self._embedder: TextEmbedding | None = None
        self._reranker: TextCrossEncoder | None = None
        self._embedding_dim: int = 512
        self._sentiment_centroids: dict[str, np.ndarray] = {}
        self._batcher: DynamicMicroBatcher[str, list[float]] | None = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _encode_raw_sync(self, texts: list[str]) -> list[list[float]]:
        assert self._embedder is not None
        vectors = list(self._embedder.embed(texts, batch_size=self.config.batch_max_size))
        return [v.astype(np.float32).tolist() for v in vectors]

    async def startup(self) -> None:
        """Load ONNX models and warm up inference sessions & sentiment prototypes."""
        loop = asyncio.get_running_loop()

        def _load_models() -> None:
            self._embedder = TextEmbedding(
                model_name=self.config.embedding_model,
                cache_dir=self.config.cache_dir,
                threads=self.config.onnx_threads,
            )
            warmup = list(self._embedder.embed(["系统预热测试文本"]))[0]
            self._embedding_dim = int(warmup.shape[0])

            # Pre-compute normalized semantic centroids for Chinese sentiment classification
            centroids: dict[str, np.ndarray] = {}
            for label, samples in _CN_SENTIMENT_PROTOTYPES.items():
                vecs = np.vstack(list(self._embedder.embed(samples)))
                centroid = vecs.mean(axis=0)
                norm = np.linalg.norm(centroid)
                centroids[label] = (centroid / norm) if norm > 0 else centroid
            self._sentiment_centroids = centroids

            if self.config.enable_reranker:
                self._reranker = TextCrossEncoder(
                    model_name=self.config.rerank_model,
                    cache_dir=self.config.cache_dir,
                    threads=self.config.onnx_threads,
                )
                # Warm up ONNX session
                list(self._reranker.rerank("warmup query", ["warmup document"]))

        await loop.run_in_executor(None, _load_models)
        self._batcher = DynamicMicroBatcher[str, list[float]](
            worker_fn=self._encode_raw_sync,
            max_batch_size=self.config.batch_max_size,
            max_wait_ms=self.config.batch_max_wait_ms,
            on_batch_executed=self.metrics.record_batch,
        )
        await self._batcher.start()
        self._ready = True

    async def shutdown(self) -> None:
        if self._batcher is not None:
            await self._batcher.stop()
        self._ready = False

    async def embed_texts(
        self, texts: list[str], use_cache: bool = True
    ) -> tuple[list[list[float]], int, float]:
        """Embed texts using LRU cache + AsyncIO dynamic micro-batching."""
        t0 = time.perf_counter()
        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        cache_hits = 0

        for idx, text in enumerate(texts):
            if use_cache:
                key = self.cache.make_key(self.config.embedding_model, text)
                cached = self.cache.get(key)
                if cached is not None:
                    results[idx] = cached
                    cache_hits += 1
                    continue
            missing_indices.append(idx)
            missing_texts.append(text)

        if missing_texts:
            assert self._batcher is not None
            computed = await self._batcher.submit(missing_texts)
            for idx, text, vec in zip(missing_indices, missing_texts, computed, strict=True):
                results[idx] = vec
                if use_cache:
                    key = self.cache.make_key(self.config.embedding_model, text)
                    self.cache.put(key, vec)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record_request(
            endpoint="/v1/embeddings",
            latency_ms=latency_ms,
            items=len(texts),
            cache_hits=cache_hits,
        )
        return [v for v in results if v is not None], cache_hits, round(latency_ms, 3)

    async def rerank_documents(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
        strategy: str = "hybrid",
    ) -> tuple[list[dict[str, Any]], float]:
        """Rerank candidate documents using ONNX Cross-Encoder and/or BGE-ZH Bi-Encoder."""
        t0 = time.perf_counter()
        loop = asyncio.get_running_loop()

        bi_scores: list[float] = []
        cross_scores: list[float] = []

        if strategy in ("hybrid", "bi_encoder") or self._reranker is None:
            all_vecs, _, _ = await self.embed_texts([query, *documents], use_cache=True)
            q_vec = np.asarray(all_vecs[0], dtype=np.float32)
            d_mat = np.asarray(all_vecs[1:], dtype=np.float32)
            raw_cos = (d_mat @ q_vec).tolist()
            # Map cosine [-1, 1] into [0, 1]
            bi_scores = [max(0.0, min(1.0, (float(c) + 1.0) / 2.0)) for c in raw_cos]

        if strategy in ("hybrid", "cross_encoder") and self._reranker is not None:
            def _run_cross() -> list[float]:
                assert self._reranker is not None
                return [float(s) for s in self._reranker.rerank(query, documents)]

            logits = await loop.run_in_executor(None, _run_cross)
            cross_scores = [_sigmoid(s) for s in logits]

        has_cjk = bool(_CJK_PATTERN.search(query))
        combined: list[float] = []
        for i in range(len(documents)):
            if strategy == "bi_encoder" or not cross_scores:
                combined.append(bi_scores[i])
            elif strategy == "cross_encoder" or not bi_scores:
                combined.append(cross_scores[i])
            else:
                # For Chinese queries, BGE-small-zh-v1.5 carries primary semantic weight
                w_bi = 0.78 if has_cjk else 0.30
                w_cross = 1.0 - w_bi
                combined.append(w_bi * bi_scores[i] + w_cross * cross_scores[i])

        ranked = sorted(
            [
                {
                    "index": idx,
                    "relevance_score": round(score, 6),
                    "text": documents[idx],
                }
                for idx, score in enumerate(combined)
            ],
            key=lambda x: x["relevance_score"],
            reverse=True,
        )
        if top_n is not None:
            ranked = ranked[:top_n]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record_request(
            endpoint="/v1/rerank",
            latency_ms=latency_ms,
            items=len(documents),
        )
        return ranked, round(latency_ms, 3)

    async def classify_texts(
        self,
        texts: list[str],
        labels: list[str] | None = None,
        temperature: float = 0.07,
    ) -> tuple[str, list[dict[str, Any]], float]:
        """Classify texts via ONNX semantic prototypes (Chinese sentiment or custom zero-shot)."""
        t0 = time.perf_counter()
        text_vecs_raw, _, _ = await self.embed_texts(texts, use_cache=True)
        text_mat = np.asarray(text_vecs_raw, dtype=np.float32)

        if labels:
            mode = "zero_shot_custom"
            label_prompts = [f"这段文本的类别或意图是：{lbl}" for lbl in labels]
            lbl_vecs_raw, _, _ = await self.embed_texts(label_prompts, use_cache=True)
            lbl_names = labels
            lbl_mat = np.asarray(lbl_vecs_raw, dtype=np.float32)
        else:
            mode = "sentiment_cn"
            lbl_names = list(self._sentiment_centroids.keys())
            lbl_mat = np.vstack([self._sentiment_centroids[k] for k in lbl_names])

        sim_matrix = text_mat @ lbl_mat.T
        predictions: list[dict[str, Any]] = []
        for idx, text in enumerate(texts):
            raw_scores = [float(s) for s in sim_matrix[idx]]
            probs = _softmax(raw_scores, temperature=temperature)
            score_map = {
                lbl: round(prob, 4) for lbl, prob in zip(lbl_names, probs, strict=True)
            }
            best_idx = int(np.argmax(probs))
            predictions.append(
                {
                    "text": text,
                    "label": lbl_names[best_idx],
                    "confidence": round(probs[best_idx], 4),
                    "scores": score_map,
                }
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record_request(
            endpoint="/v1/classify",
            latency_ms=latency_ms,
            items=len(texts),
        )
        return mode, predictions, round(latency_ms, 3)

    async def run_live_benchmark(self, num_texts: int = 32, concurrency: int = 8) -> dict[str, Any]:
        """Compare sequential single-item ONNX vs concurrent dynamic micro-batching vs LRU cache."""
        sample_pool = [
            "物流速度非常快，降噪耳机音质清晰通透，续航也很强！",
            "企业员工一线城市出差住宿报销标准为500元每晚，需提供电子专票。",
            "质量太差了，用了一天就出现断连，客服态度还很敷衍，避雷！",
            "4K便携显示器色彩还原准确，办公娱乐都很流畅，性价比很高。",
            "FastEmbed 基于 ONNX Runtime 实现轻量级高并发向量推理服务。",
            "Text-to-SQL 安全沙箱通过 AST 语法树拦截高危写操作保障生产库安全。",
            "混合检索结合 BM25 稀疏召回与 BGE 稠密向量重排显著提升 Recall@5。",
            "商品包装完好，但是电池容量略低于宣传，整体表现中规中矩。",
        ]
        texts = [f"{sample_pool[i % len(sample_pool)]} [bench#{i}]" for i in range(num_texts)]
        loop = asyncio.get_running_loop()

        # 1. Sequential unbatched ONNX calls (1 text per session.run)
        t_seq0 = time.perf_counter()
        for t in texts:
            await loop.run_in_executor(None, self._encode_raw_sync, [t])
        seq_ms = (time.perf_counter() - t_seq0) * 1000.0

        # 2. Concurrent requests coalesced by DynamicMicroBatcher (cache bypassed)
        sem = asyncio.Semaphore(concurrency)

        async def _one_uncached(txt: str) -> None:
            async with sem:
                await self.embed_texts([txt], use_cache=False)

        t_bat0 = time.perf_counter()
        await asyncio.gather(*(_one_uncached(t) for t in texts))
        bat_ms = (time.perf_counter() - t_bat0) * 1000.0

        # 3. Warm cache and measure cached hit throughput
        await self.embed_texts(texts, use_cache=True)
        t_cac0 = time.perf_counter()
        await asyncio.gather(*(self.embed_texts([t], use_cache=True) for t in texts))
        cac_ms = max(0.01, (time.perf_counter() - t_cac0) * 1000.0)

        return {
            "model": self.config.embedding_model,
            "num_texts": num_texts,
            "concurrency": concurrency,
            "sequential_total_ms": round(seq_ms, 2),
            "sequential_throughput_tps": round(num_texts / (seq_ms / 1000.0), 1),
            "batched_total_ms": round(bat_ms, 2),
            "batched_throughput_tps": round(num_texts / (bat_ms / 1000.0), 1),
            "speedup_ratio": round(seq_ms / max(bat_ms, 0.01), 2),
            "cached_total_ms": round(cac_ms, 2),
            "cache_speedup_ratio": round(seq_ms / cac_ms, 1),
        }

    def get_stats(self) -> dict[str, Any]:
        cache_dict = asdict(self.cache.stats())
        snap = self.metrics.snapshot(cache_stats=cache_dict)
        snap["models"] = {
            "embedding_model": self.config.embedding_model,
            "embedding_dim": self._embedding_dim,
            "rerank_model": self.config.rerank_model if self._reranker else None,
            "onnx_threads": self.config.onnx_threads,
            "batch_max_size": self.config.batch_max_size,
            "batch_max_wait_ms": self.config.batch_max_wait_ms,
        }
        return snap
