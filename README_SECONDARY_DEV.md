# FastEmbed-Serving（基于 `qdrant/fastembed` 二次开发）

> **开源底座说明**：本项目基于 GitHub 高星开源项目 [`qdrant/fastembed`](https://github.com/qdrant/fastembed)（Apache-2.0 License）进行深度二次开发。完整保留上游 ONNX Runtime 向量化与 Cross-Encoder 核心库及原始 `LICENSE` / `NOTICE`，在其基础上扩展了生产级高并发推理微服务网关、动态微批调度、LRU 语义缓存、中文零样本分类与实时监控观测能力。

## 核心二次开发亮点（相比上游纯 Python 库）

1. **AsyncIO 动态微批调度引擎（`fastembed_serving/batcher.py`）**
   - 上游 `fastembed` 仅为同步/进程内库。二开新增异步动态微批队列（可配置 `max_batch_size=32`、`max_wait_ms=10ms`），自动将高并发到达的单条/小批量 HTTP 请求合批送入 ONNX Runtime 一次前向推理，再按切片精确回传各请求 `Future`。
2. **多标准协议兼容推理网关（`fastembed_serving/server.py`）**
   - `POST /v1/embeddings`：**100% 兼容 OpenAI Embeddings API**，可直接作为 `LightRAG-Enterprise`、LangChain、LlamaIndex 的本地私有化向量后端。
   - `POST /v1/rerank`：**兼容 Cohere / Jina Rerank API**，并新增中英文自适应融合精排策略（ONNX Cross-Encoder + `BAAI/bge-small-zh-v1.5` 双塔语义融合）。
   - `POST /v1/classify`：基于 ONNX 语义原型矩阵的多标签零样本与中文评论情感分类接口，无需额外微调即可对电商评论、客服工单、自定义标签实时推理。
3. **线程安全 LRU 向量缓存与可观测性（`cache.py` / `metrics.py`）**
   - 内置 SHA-256 键控 LRU 缓存，支持高频查询微秒级命中返回。
   - 实时计算 P50 / P95 / P99 延迟分位数、吞吐量与动态微批平均 Batch 大小，暴露标准 **Prometheus `/metrics`** 端点与可视化暗黑风 Web 控制台（`GET /`）。

## 快速启动

```bash
# 在项目根目录运行（默认监听 http://127.0.0.1:8081）
python -m fastembed_serving.server

# 运行单元测试
pytest tests/test_serving.py -v

# 运行真实 ONNX 性能压测（逐条 vs 动态微批 vs LRU 缓存）
python benchmarks/run_onnx_benchmark.py
```
