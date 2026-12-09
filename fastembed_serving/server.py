"""FastAPI ONNX Inference Gateway Server built on top of qdrant/fastembed."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse

from fastembed_serving import __version__
from fastembed_serving.config import ServingConfig, get_config
from fastembed_serving.engine import FastEmbedInferenceEngine
from fastembed_serving.schemas import (
    BenchmarkRequest,
    BenchmarkResponse,
    ClassificationItem,
    ClassifyRequest,
    ClassifyResponse,
    EmbeddingItem,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
    RerankDocument,
    RerankRequest,
    RerankResponse,
    RerankResultItem,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(config: ServingConfig | None = None) -> FastAPI:
    cfg = config or get_config()
    engine = FastEmbedInferenceEngine(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.startup()
        try:
            yield
        finally:
            await engine.shutdown()

    app = FastAPI(
        title="FastEmbed-Serving | ONNX High-Performance Inference Gateway",
        description=(
            "Secondary development on top of qdrant/fastembed (Apache-2.0): "
            "OpenAI-compatible /v1/embeddings, Cohere-compatible /v1/rerank, "
            "Zero-Shot & Chinese Sentiment /v1/classify, AsyncIO Dynamic Micro-Batching, "
            "LRU Vector Cache, and Prometheus Observability."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _verify_auth(authorization: str | None = Header(default=None)) -> None:
        if not cfg.api_key:
            return
        if not authorization or authorization != f"Bearer {cfg.api_key}":
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index_page() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if html_file.exists():
            return HTMLResponse(html_file.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>FastEmbed-Serving</h1><p>Visit <a href='/docs'>/docs</a></p>")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok" if engine.is_ready else "warming_up",
            "ready": engine.is_ready,
            "embedding_model": cfg.embedding_model,
            "embedding_dim": engine.embedding_dim,
            "rerank_model": cfg.rerank_model if cfg.enable_reranker else None,
            "upstream": "qdrant/fastembed (Apache-2.0)",
        }

    @app.get("/v1/models", dependencies=[Depends(_verify_auth)])
    async def list_models() -> dict[str, Any]:
        models = [
            {
                "id": cfg.embedding_model,
                "object": "model",
                "owned_by": "fastembed-onnx",
                "task": "embedding",
                "dimension": engine.embedding_dim,
            }
        ]
        if cfg.enable_reranker:
            models.append(
                {
                    "id": cfg.rerank_model,
                    "object": "model",
                    "owned_by": "fastembed-onnx",
                    "task": "rerank",
                }
            )
        return {"object": "list", "data": models}

    @app.post("/v1/embeddings", response_model=EmbeddingResponse, dependencies=[Depends(_verify_auth)])
    async def create_embeddings(req: EmbeddingRequest) -> EmbeddingResponse:
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        if not texts:
            raise HTTPException(status_code=400, detail="input must be non-empty")

        vectors, cache_hits, latency_ms = await engine.embed_texts(texts, use_cache=req.use_cache)
        approx_tokens = sum(max(1, len(t) // 2) for t in texts)
        return EmbeddingResponse(
            data=[EmbeddingItem(index=i, embedding=vec) for i, vec in enumerate(vectors)],
            model=cfg.embedding_model,
            usage=EmbeddingUsage(prompt_tokens=approx_tokens, total_tokens=approx_tokens),
            latency_ms=latency_ms,
            cache_hits=cache_hits,
        )

    @app.post("/v1/rerank", response_model=RerankResponse, dependencies=[Depends(_verify_auth)])
    async def rerank(req: RerankRequest) -> RerankResponse:
        ranked, latency_ms = await engine.rerank_documents(
            query=req.query,
            documents=req.documents,
            top_n=req.top_n,
            strategy=req.strategy,
        )
        items = [
            RerankResultItem(
                index=r["index"],
                relevance_score=r["relevance_score"],
                document=RerankDocument(text=r["text"]) if req.return_documents else None,
            )
            for r in ranked
        ]
        return RerankResponse(
            model=f"{cfg.rerank_model} + {cfg.embedding_model}" if req.strategy == "hybrid" else cfg.rerank_model,
            strategy=req.strategy,
            results=items,
            latency_ms=latency_ms,
        )

    @app.post("/v1/classify", response_model=ClassifyResponse, dependencies=[Depends(_verify_auth)])
    async def classify(req: ClassifyRequest) -> ClassifyResponse:
        mode, preds, latency_ms = await engine.classify_texts(
            texts=req.texts,
            labels=req.labels,
            temperature=req.temperature,
        )
        return ClassifyResponse(
            model=cfg.embedding_model,
            mode=mode,  # type: ignore[arg-type]
            predictions=[ClassificationItem(**p) for p in preds],
            latency_ms=latency_ms,
        )

    @app.post("/predict", dependencies=[Depends(_verify_auth)])
    async def predict_single(payload: dict[str, Any]) -> dict[str, Any]:
        """Single-text Chinese sentiment inference endpoint (Sentix-Serve compatible)."""
        text = str(payload.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="Field 'text' must be a non-empty string")
        labels = payload.get("labels")
        mode, preds, latency_ms = await engine.classify_texts(texts=[text], labels=labels)
        p = preds[0]
        return {
            "model": cfg.embedding_model,
            "mode": mode,
            "text": p["text"],
            "sentiment": p["label"],
            "label": p["label"],
            "confidence": p["confidence"],
            "scores": p["scores"],
            "latency_ms": latency_ms,
        }

    @app.post("/predict/batch", dependencies=[Depends(_verify_auth)])
    async def predict_batch(payload: dict[str, Any]) -> dict[str, Any]:
        """Async batch Chinese sentiment inference endpoint (Sentix-Serve compatible)."""
        texts = payload.get("texts")
        if not isinstance(texts, list) or not texts:
            raise HTTPException(status_code=400, detail="Field 'texts' must be a non-empty list")
        cleaned = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned:
            raise HTTPException(status_code=400, detail="No valid non-empty texts provided")
        labels = payload.get("labels")
        mode, preds, latency_ms = await engine.classify_texts(texts=cleaned, labels=labels)
        return {
            "model": cfg.embedding_model,
            "mode": mode,
            "count": len(preds),
            "results": [
                {
                    "text": p["text"],
                    "sentiment": p["label"],
                    "label": p["label"],
                    "confidence": p["confidence"],
                    "scores": p["scores"],
                }
                for p in preds
            ],
            "latency_ms": latency_ms,
        }

    @app.post("/v1/benchmark", response_model=BenchmarkResponse, dependencies=[Depends(_verify_auth)])
    async def run_benchmark(req: BenchmarkRequest) -> BenchmarkResponse:
        res = await engine.run_live_benchmark(
            num_texts=req.num_texts,
            concurrency=req.concurrency,
        )
        return BenchmarkResponse(**res)

    @app.get("/v1/stats")
    async def stats() -> dict[str, Any]:
        return engine.get_stats()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> PlainTextResponse:
        cache_dict = engine.get_stats().get("cache", {})
        return PlainTextResponse(engine.metrics.export_prometheus(cache_stats=cache_dict))

    app.state.engine = engine
    return app


app = create_app()


def main() -> None:
    cfg = get_config()
    uvicorn.run(
        "fastembed_serving.server:app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
