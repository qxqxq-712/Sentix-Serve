FROM python:3.12-slim AS builder
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir --prefix=/install \
    fastapi uvicorn httpx openai numpy onnxruntime tokenizers huggingface-hub loguru mmh3 py-rust-stemmers tqdm pillow

FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY . /app

ENV PYTHONPATH=/app
ENV FASTEMBED_HOST=0.0.0.0
ENV FASTEMBED_PORT=8081

EXPOSE 8081
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8081/health')"
CMD ["python", "-m", "fastembed_serving.server"]
