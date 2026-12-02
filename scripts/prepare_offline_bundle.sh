#!/usr/bin/env bash
# =============================================================================
# Prepare 100% Offline Model Bundle for AI4Industry Challenge 2026 (A30 / L40)
# Run ONCE on a machine with Internet BEFORE competition day (18/12/2026).
#
# Downloads:
#   1. Phase-0 OCR (outside 7B cap): llamaindex/OCRia-1-GGUF (Q8_0 + mmproj-f16)
#   2. Phase 1-3 Inference (TOTAL = 5.158B <= 7.0B):
#      - Qwen/Qwen3-4B-Instruct-2507 (BF16, 4.022B, Apache-2.0)
#      - BAAI/bge-m3 (0.568B, MIT)
#      - BAAI/bge-reranker-v2-m3 (0.568B, MIT)
# =============================================================================
set -euo pipefail

MODELS_DIR="${1:-./models}"
mkdir -p "${MODELS_DIR}/OCRia-1-GGUF" "${MODELS_DIR}/Qwen3-4B-Instruct-2507" "${MODELS_DIR}/hf"

export HF_HOME="$(cd "${MODELS_DIR}/hf" && pwd)"

echo "[1/4] Downloading llamaindex/OCRia-1-GGUF (OCRia-1-Q8_0.gguf + mmproj-OCRia-1-f16.gguf)..."
python3 - <<PY
from huggingface_hub import hf_hub_download
for fn in ("OCRia-1-Q8_0.gguf", "mmproj-OCRia-1-f16.gguf"):
    p = hf_hub_download(
        repo_id="llamaindex/OCRia-1-GGUF",
        filename=fn,
        local_dir="${MODELS_DIR}/OCRia-1-GGUF",
    )
    print("  OK:", p)
PY

echo "[2/4] Downloading Qwen/Qwen3-4B-Instruct-2507 (BF16)..."
python3 - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="Qwen/Qwen3-4B-Instruct-2507",
    local_dir="${MODELS_DIR}/Qwen3-4B-Instruct-2507",
)
print("  OK:", p)
PY

echo "[3/4] Caching BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 into ${HF_HOME}..."
python3 - <<PY
from huggingface_hub import snapshot_download
for repo in ("BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"):
    p = snapshot_download(repo_id=repo)
    print("  OK:", repo, "->", p)
PY

echo "[4/4] Pulling Docker images for offline deployment..."
docker pull ghcr.io/ggml-org/llama.cpp:server-cuda
docker pull vllm/vllm-openai:latest
docker compose -f docker-compose.a30-l40.yml build app

echo ""
echo "DONE! Offline bundle ready under ${MODELS_DIR}/"
echo "Verify compliance: indrag audit-offline --env-file configs/competition_a30_l40_duel.env"
