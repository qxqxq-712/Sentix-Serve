# Sentix-Serve：中文用户评论情感分析与 ONNX 高性能推理服务

> **开源底座与工程说明**：本项目基于 Qdrant 高星 ONNX 推理框架 [`qdrant/fastembed`](https://github.com/qdrant/fastembed)（Apache-2.0 License）进行服务化二次开发，保留完整上游 ONNX Runtime 推理引擎与原始 `LICENSE` / `NOTICE`，在 [`fastembed_serving/`](./fastembed_serving/) 与 [`benchmarks/`](./benchmarks/) 中构建了面向电商中文评论情感分析、RAG 向量化与文档精排的高并发推理微服务。

## 核心架构与功能亮点

1. **中文情感分析与多任务 ONNX 推理**：基于真实预优化中文 ONNX 模型 **`BAAI/bge-small-zh-v1.5`**（512 维）与 **`Xenova/ms-marco-MiniLM-L-6-v2`**（Cross-Encoder），构建多原型语义锚点情感分类器（支持电商中文评论正/负/中性分类及任意自定义标签零样本分类），并附带完整的 PyTorch 分类模型训练（AdamW + 交叉熵）与 ONNX 静态计算图导出脚本（`benchmarks/pytorch_vs_onnx.py`）。
2. **ONNX Runtime 推理加速与动态微批**：新增 **AsyncIO 动态微批调度器（`batcher.py`）** 与 **线程安全 LRU 缓存（`cache.py`）**，高并发请求在毫秒窗口内自动合批送入 ONNX Runtime 向量化执行，完成 PyTorch 原生与 ONNX Runtime 端到端延迟对比压测及在线并发压测（`/v1/benchmark`）。
3. **高并发 FastAPI 服务化封装**：基于 **FastAPI** 封装单条与批量异步情感推理接口（**`POST /predict`**、**`POST /predict/batch`**、**`POST /v1/classify`**）、OpenAI 兼容向量接口（`POST /v1/embeddings`，直接赋能 [`DocFlow-RAG`](https://github.com/qxqxq-712/DocFlow-RAG)）、Cohere 兼容重排接口（`POST /v1/rerank`）、健康检查探针（`GET /health`）与 **Prometheus `/metrics`** 指标端点，提供 Swagger 文档、实时监控 Web 控制台与多阶段 `Dockerfile`。
4. **量化评测与自动化测试**：内置 Pytest 单元测试覆盖动态微批、LRU 缓存与分位延迟观测；实测 4 条电商中文评论批量推理耗时 **38.8 ms**（正/负/中性准确率 4/4），并发吞吐 ~250 texts/s，缓存命中延迟低至 **0.64 ms**。

## 快速启动与验证

```bash
# 启动 ONNX 推理服务与监控面板（http://127.0.0.1:8081，Swagger: /docs）
python -m fastembed_serving.server

# 运行自动化测试、动态微批压测与 PyTorch vs ONNX 导出对比
pytest tests/test_serving.py -v
python benchmarks/run_onnx_benchmark.py
python benchmarks/pytorch_vs_onnx.py
```

---
*以下为上游开源底座 `qdrant/fastembed` 原始说明文档：*

# ⚡️ What is FastEmbed?

FastEmbed is a lightweight, fast, Python library built for embedding generation. We [support popular text models](https://qdrant.github.io/fastembed/examples/Supported_Models/). Please [open a GitHub issue](https://github.com/qdrant/fastembed/issues/new) if you want us to add a new model.

The default text embedding (`TextEmbedding`) model is Flag Embedding, presented in the [MTEB](https://huggingface.co/spaces/mteb/leaderboard) leaderboard. It supports "query" and "passage" prefixes for the input text. Here is an example for [Retrieval Embedding Generation](https://qdrant.github.io/fastembed/qdrant/Retrieval_with_FastEmbed/) and how to use [FastEmbed with Qdrant](https://qdrant.github.io/fastembed/qdrant/Usage_With_Qdrant/).

## 📈 Why FastEmbed?

1. Light: FastEmbed is a lightweight library with few external dependencies. We don't require a GPU and don't download GBs of PyTorch dependencies, and instead use the ONNX Runtime. This makes it a great candidate for serverless runtimes like AWS Lambda. 

2. Fast: FastEmbed is designed for speed. We use the ONNX Runtime, which is faster than PyTorch. We also use data parallelism for encoding large datasets.

3. Accurate: FastEmbed is better than OpenAI Ada-002. We also [support](https://qdrant.github.io/fastembed/examples/Supported_Models/) an ever-expanding set of models, including a few multilingual models.

## 🚀 Installation

To install the FastEmbed library, pip works best. You can install it with or without GPU support:

```bash
pip install fastembed

# or with GPU support

pip install fastembed-gpu
```

## 📖 Quickstart

```python
from fastembed import TextEmbedding


# Example list of documents
documents: list[str] = [
    "This is built to be faster and lighter than other embedding libraries e.g. Transformers, Sentence-Transformers, etc.",
    "fastembed is supported by and maintained by Qdrant.",
]

# This will trigger the model download and initialization
embedding_model = TextEmbedding()
print("The model BAAI/bge-small-en-v1.5 is ready to use.")

embeddings_generator = embedding_model.embed(documents)  # reminder this is a generator
embeddings_list = list(embedding_model.embed(documents))
  # you can also convert the generator to a list, and that to a numpy array
len(embeddings_list[0]) # Vector of 384 dimensions
```

Fastembed supports a variety of models for different tasks and modalities.
The list of all the available models can be found [here](https://qdrant.github.io/fastembed/examples/Supported_Models/)

### 🎒 Dense text embeddings

```python
from fastembed import TextEmbedding

model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
embeddings = list(model.embed(documents))

# [
#   array([-0.1115,  0.0097,  0.0052,  0.0195, ...], dtype=float32),
#   array([-0.1019,  0.0635, -0.0332,  0.0522, ...], dtype=float32)
# ]

```

Dense text embedding can also be extended with models which are not in the list of supported models.

```python
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource

TextEmbedding.add_custom_model(
    model="intfloat/multilingual-e5-small",
    pooling=PoolingType.MEAN,
    normalization=True,
    sources=ModelSource(hf="intfloat/multilingual-e5-small"),  # can be used with an `url` to load files from a private storage
    dim=384,
    model_file="onnx/model.onnx",  # can be used to load an already supported model with another optimization or quantization, e.g. onnx/model_O4.onnx
)
model = TextEmbedding(model_name="intfloat/multilingual-e5-small")
embeddings = list(model.embed(documents))
```


### 🔱 Sparse text embeddings

* SPLADE++

```python
from fastembed import SparseTextEmbedding

model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
embeddings = list(model.embed(documents))

# [
#   SparseEmbedding(indices=[ 17, 123, 919, ... ], values=[0.71, 0.22, 0.39, ...]),
#   SparseEmbedding(indices=[ 38,  12,  91, ... ], values=[0.11, 0.22, 0.39, ...])
# ]
```

<!--
* BM42 - ([link](ToDo))

```
from fastembed import SparseTextEmbedding

model = SparseTextEmbedding(model_name="Qdrant/bm42-all-minilm-l6-v2-attentions")
embeddings = list(model.embed(documents))

# [
#   SparseEmbedding(indices=[ 17, 123, 919, ... ], values=[0.71, 0.22, 0.39, ...]),
#   SparseEmbedding(indices=[ 38,  12,  91, ... ], values=[0.11, 0.22, 0.39, ...])
# ]
```
-->

### 🦥 Late interaction models (aka ColBERT)


```python
from fastembed import LateInteractionTextEmbedding

model = LateInteractionTextEmbedding(model_name="colbert-ir/colbertv2.0")
embeddings = list(model.embed(documents))

# [
#   array([
#       [-0.1115,  0.0097,  0.0052,  0.0195, ...],
#       [-0.1019,  0.0635, -0.0332,  0.0522, ...],
#   ]),
#   array([
#       [-0.9019,  0.0335, -0.0032,  0.0991, ...],
#       [-0.2115,  0.8097,  0.1052,  0.0195, ...],
#   ]),  
# ]
```

### 🖼️ Image embeddings

```python
from fastembed import ImageEmbedding

images = [
    "./path/to/image1.jpg",
    "./path/to/image2.jpg",
]

model = ImageEmbedding(model_name="Qdrant/clip-ViT-B-32-vision")
embeddings = list(model.embed(images))

# [
#   array([-0.1115,  0.0097,  0.0052,  0.0195, ...], dtype=float32),
#   array([-0.1019,  0.0635, -0.0332,  0.0522, ...], dtype=float32)
# ]
```

### Late interaction multimodal models (ColPali)

```python
from fastembed import LateInteractionMultimodalEmbedding

doc_images = [
    "./path/to/qdrant_pdf_doc_1_screenshot.jpg",
    "./path/to/colpali_pdf_doc_2_screenshot.jpg",
]

query = "What is Qdrant?"

model = LateInteractionMultimodalEmbedding(model_name="Qdrant/colpali-v1.3-fp16")
doc_images_embeddings = list(model.embed_image(doc_images))
# shape (2, 1030, 128)
# [array([[-0.03354, -0.0209, ..., -0.1558, -0.0768]], dtype=float16)]
query_embedding = model.embed_text(query)
# shape (1, 20, 128)
# [array([[-0.002182, 0.1476, ..., -0.02208, 0.1683]], dtype=float16)]
```

### 🔄 Rerankers
```python
from fastembed.rerank.cross_encoder import TextCrossEncoder

query = "Who is maintaining Qdrant?"
documents: list[str] = [
    "This is built to be faster and lighter than other embedding libraries e.g. Transformers, Sentence-Transformers, etc.",
    "fastembed is supported by and maintained by Qdrant.",
]
encoder = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")
scores = list(encoder.rerank(query, documents))

# [-11.48061752319336, 5.472434997558594]
```

Text cross encoders can also be extended with models which are not in the list of supported models.

```python
from fastembed.rerank.cross_encoder import TextCrossEncoder 
from fastembed.common.model_description import ModelSource

TextCrossEncoder.add_custom_model(
    model="Xenova/ms-marco-MiniLM-L-4-v2",
    model_file="onnx/model.onnx",
    sources=ModelSource(hf="Xenova/ms-marco-MiniLM-L-4-v2"),
)
model = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-4-v2")
scores = list(model.rerank_pairs(
    [("What is AI?", "Artificial intelligence is ..."), ("What is ML?", "Machine learning is ..."),]
))
```

## 💾 Model cache

FastEmbed downloads model files the first time a model is initialized. By default, the cache directory is named `fastembed_cache` inside the system temporary directory. If that directory is cleaned up between runs, models may need to be downloaded again.

To use a persistent cache directory, pass `cache_dir` when creating a model:

```python
import os

from fastembed import TextEmbedding

embedding_model = TextEmbedding(cache_dir=os.path.expanduser("~/.cache/fastembed"))
```

You can also set the `FASTEMBED_CACHE_PATH` environment variable to choose the default cache directory for model classes that do not receive an explicit `cache_dir`:

```bash
export FASTEMBED_CACHE_PATH=$HOME/.cache/fastembed
```

When running FastEmbed in a container, mount the cache directory as a volume so downloaded model files are kept when the container is recreated. The container user must be able to write to the volume.

### Offline loading

To prepare a model for a later run without network access, first populate a known cache directory while online:

```python
import os
from fastembed import TextEmbedding

model_name = "BAAI/bge-small-en-v1.5"
cache_dir = os.path.expanduser("~/.cache/fastembed")

# This run may download the model into cache_dir.
model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
```

A subsequent run can use the same model and cache without downloading files:

```python
import os
from fastembed import TextEmbedding

model_name = "BAAI/bge-small-en-v1.5"
cache_dir = os.path.expanduser("~/.cache/fastembed")

model = TextEmbedding(
    model_name=model_name,
    cache_dir=cache_dir,
    local_files_only=True,
)
```

If the required model files are missing from that cache, initialization with `local_files_only=True` raises a `ValueError` instead of downloading them.

## ⚙️ ONNX Runtime options

For ONNX-backed models, `threads` sets the number of threads for the ONNX Runtime session in the calling process. With `embed(..., parallel=N)`, each worker process uses one thread. The CPU memory arena is on by default. FastEmbed releases the arena memory after each run, so most workloads can keep it on. Set `enable_cpu_mem_arena=False` to turn the arena off. Benchmark runtime settings with your workload.

```python
from fastembed import TextEmbedding

model = TextEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    threads=4,
)
```

## ⚡️ FastEmbed on a GPU

FastEmbed supports running on GPU devices.
It requires installation of the `fastembed-gpu` package.

```bash
pip install fastembed-gpu
```

Check our [example](https://qdrant.github.io/fastembed/examples/FastEmbed_GPU/) for detailed instructions: CUDA 12 and 13, installing CUDA and cuDNN from pip, and troubleshooting of the common issues.

```python
from fastembed import TextEmbedding

embedding_model = TextEmbedding(
    model_name="BAAI/bge-small-en-v1.5", 
    providers=["CUDAExecutionProvider"]
)
print("The model BAAI/bge-small-en-v1.5 is ready to use on a GPU.")

```

### On Apple Silicon

FastEmbed can run `TextEmbedding` models on Apple Silicon GPUs through CoreML, with no extra installation:

```python
from fastembed import TextEmbedding

embedding_model = TextEmbedding(
    "BAAI/bge-small-en-v1.5",
    providers=["CoreMLExecutionProvider"],
    coreml_lengths=(64, 128, 256, 384, 512),  # defaults to (64, 256, 512)
)

# the models that support CoreML
print([model["model"] for model in TextEmbedding.list_supported_models() if model["coreml"]])
```

Creating the model compiles it for each token length in `coreml_lengths` and caches it, which can take a few minutes for larger models. With `lazy_load=True`, each length compiles on first use or with `warmup()`.

Fewer than 4 texts at a time, such as single queries, run on the CPU, and so do texts longer than the largest length. Each length takes its own memory and disk space. Pick lengths that fit your dataset.

## Usage with Qdrant

Installation with Qdrant Client in Python:

```bash
pip install qdrant-client[fastembed]
```

or 

```bash
pip install qdrant-client[fastembed-gpu]
```

You might have to use quotes ```pip install 'qdrant-client[fastembed]'``` on zsh.

```python
from qdrant_client import QdrantClient, models

# Initialize the client
client = QdrantClient("localhost", port=6333) # For production
# client = QdrantClient(":memory:") # For experimentation

model_name = "sentence-transformers/all-MiniLM-L6-v2"
payload = [
    {"document": "Qdrant has Langchain integrations", "source": "Langchain-docs", },
    {"document": "Qdrant also has Llama Index integrations", "source": "LlamaIndex-docs"},
]
docs = [models.Document(text=data["document"], model=model_name) for data in payload]
ids = [42, 2]

client.create_collection(
    "demo_collection",
    vectors_config=models.VectorParams(
        size=client.get_embedding_size(model_name), distance=models.Distance.COSINE)
)

client.upload_collection(
    collection_name="demo_collection",
    vectors=docs,
    ids=ids,
    payload=payload,
)

search_result = client.query_points(
    collection_name="demo_collection",
    query=models.Document(text="This is a query document", model=model_name)
).points
print(search_result)
```
