"""Pydantic v2 request/response schemas (OpenAI Embeddings + Cohere Rerank + Classification)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# --- OpenAI-compatible /v1/embeddings ---
class EmbeddingRequest(BaseModel):
    input: str | list[str] = Field(..., description="Text or list of texts to embed")
    model: str = Field(default="BAAI/bge-small-zh-v1.5", description="Embedding model name")
    encoding_format: Literal["float"] = "float"
    use_cache: bool = Field(default=True, description="Whether to use LRU embedding cache")


class EmbeddingItem(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[EmbeddingItem]
    model: str
    usage: EmbeddingUsage
    latency_ms: float
    cache_hits: int


# --- Cohere / Jina-compatible /v1/rerank ---
class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query")
    documents: list[str] = Field(..., min_length=1, description="Candidate documents to rerank")
    model: str | None = Field(default=None, description="Optional reranker model identifier")
    top_n: int | None = Field(default=None, ge=1, description="Return top N documents")
    return_documents: bool = Field(default=True, description="Include document text in results")
    strategy: Literal["hybrid", "cross_encoder", "bi_encoder"] = Field(
        default="hybrid",
        description="hybrid combines ONNX Cross-Encoder + BGE-ZH bi-encoder cosine for best CJK/EN accuracy",
    )


class RerankDocument(BaseModel):
    text: str


class RerankResultItem(BaseModel):
    index: int
    relevance_score: float
    document: RerankDocument | None = None


class RerankResponse(BaseModel):
    model: str
    strategy: str
    results: list[RerankResultItem]
    latency_ms: float


# --- Zero-Shot / Sentiment Classification /v1/classify ---
class ClassifyRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128, description="Texts to classify")
    labels: list[str] | None = Field(
        default=None,
        description="Optional custom labels for zero-shot classification. Defaults to Chinese e-commerce sentiment.",
    )
    temperature: float = Field(default=0.07, gt=0.001, le=2.0)


class ClassificationItem(BaseModel):
    text: str
    label: str
    confidence: float
    scores: dict[str, float]


class ClassifyResponse(BaseModel):
    model: str
    mode: Literal["sentiment_cn", "zero_shot_custom"]
    predictions: list[ClassificationItem]
    latency_ms: float


# --- Online Benchmark /v1/benchmark ---
class BenchmarkRequest(BaseModel):
    num_texts: int = Field(default=32, ge=4, le=128)
    concurrency: int = Field(default=8, ge=1, le=32)


class BenchmarkResponse(BaseModel):
    model: str
    num_texts: int
    concurrency: int
    sequential_total_ms: float
    sequential_throughput_tps: float
    batched_total_ms: float
    batched_throughput_tps: float
    speedup_ratio: float
    cached_total_ms: float
    cache_speedup_ratio: float
