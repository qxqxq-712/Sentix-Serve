"""PyTorch sentiment classifier training -> ONNX static graph export -> PyTorch vs ONNX Runtime CPU benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn


class TextSentimentNet(nn.Module):
    """Lightweight neural sentiment classifier (EmbeddingBag + MLP) for PyTorch -> ONNX benchmark."""

    def __init__(self, vocab_size: int = 4096, embed_dim: int = 128, num_classes: int = 3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, 128)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids).mean(dim=1)
        return self.fc2(self.act(self.fc1(emb)))


def run_benchmark() -> dict[str, float]:
    torch.manual_seed(42)
    model = TextSentimentNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    # Quick synthetic sentiment training loop (AdamW + CrossEntropyLoss)
    x_train = torch.randint(1, 4096, (256, 48), dtype=torch.long)
    y_train = torch.randint(0, 3, (256,), dtype=torch.long)
    model.train()
    for _ in range(8):
        optimizer.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    export_dir = Path(__file__).resolve().parent.parent / ".model_cache"
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / "sentix_classifier.onnx"

    sample_input = torch.randint(1, 4096, (1, 48), dtype=torch.long)
    torch.onnx.export(
        model,
        (sample_input,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    np_input = sample_input.numpy()

    # Warmup
    with torch.no_grad():
        for _ in range(20):
            model(sample_input)
    for _ in range(20):
        sess.run(None, {"input_ids": np_input})

    iters = 300
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            model(sample_input)
    pt_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, {"input_ids": np_input})
    ort_ms = (time.perf_counter() - t1) * 1000.0 / iters

    return {
        "pytorch_avg_ms": round(pt_ms, 4),
        "onnxruntime_avg_ms": round(ort_ms, 4),
        "speedup_ratio": round(pt_ms / max(ort_ms, 1e-6), 2),
        "onnx_model_kb": round(onnx_path.stat().st_size / 1024.0, 1),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
