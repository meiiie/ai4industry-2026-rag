# =============================================================================
# AI4Industry Challenge 2026 — 100% Offline Competition Container
# Pre-bakes LiteParse + OCRia-nano-1 (8.1M CPU) + ONNX Embedding + Cross-Encoder
# so the container runs cleanly under `--network none` or isolated Docker bridge.
# =============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/models/hf \
    FASTEMBED_CACHE_PATH=/opt/models/fastembed \
    INDRAG_OFFLINE_ONLY=true \
    INDRAG_FASTEMBED_CACHE_DIR=/opt/models/fastembed

WORKDIR /app

# Minimal OS deps (zero Playwright/LibreOffice/Chromium bloat)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md THIRD_PARTY_NOTICES.md ./
COPY src ./src
COPY harness ./harness

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Pre-bake OCRia-nano-1 (~48MB, SHA-256 verified) + ONNX Embedding + Cross-Encoder
ARG PREBAKE_MODELS=true
RUN if [ "$PREBAKE_MODELS" = "true" ]; then \
      lit models pull ocria-nano && \
      python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
        TextEmbedding('Qwen/Qwen3-Embedding-0.6B-Q', cache_dir='/opt/models/fastembed'); \
        TextCrossEncoder('BAAI/bge-reranker-v2-m3-int8', cache_dir='/opt/models/fastembed')"; \
    fi

# Enforce offline HuggingFace / FastEmbed mode at runtime
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY data ./data

EXPOSE 8080
CMD ["indrag", "serve", "--host", "0.0.0.0", "--port", "8080"]
