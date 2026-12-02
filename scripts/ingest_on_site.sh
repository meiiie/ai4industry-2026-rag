#!/usr/bin/env bash
# =============================================================================
# One-Command On-Site Competition Workflow (NVIDIA A30 24GB / L40 48GB)
#
# Phase 0 (OCR + Indexing):
#   1. Stops vLLM if running so OCRia-1 has full GPU VRAM.
#   2. Starts `ocria-vlm` (llamaindex/OCRia-1 Q8_0, parallel=4).
#   3. Runs `indrag ingest --parser ocria_vlm` -> builds FAISS + SQLite + BM25s
#      + sparse_index.json inside ./data/index_live_match (resumable checkpoints).
#   4. Stops `ocria-vlm` to release 100% of its GPU VRAM.
#
# Phase 1-3 (Live 90s Duel Mode):
#   5. Starts `vllm` (Qwen3-4B-Instruct-2507 BF16) + `app` (BGE-M3 + Reranker
#      + SafePythonSandbox + Live Duel Console UI at http://127.0.0.1:8080).
# =============================================================================
set -euo pipefail

KB_DIR="${1:-./data/raw_pdfs/live_match}"
COMPOSE="docker compose -f docker-compose.a30-l40.yml"

if [ ! -f .env ]; then
  echo "[Setup] Copying configs/competition_a30_l40_duel.env -> .env"
  cp configs/competition_a30_l40_duel.env .env
fi

if [ ! -d "${KB_DIR}" ]; then
  echo "ERROR: KB directory not found: ${KB_DIR}"
  echo "Usage: $0 <path_to_btc_pdf_folder>"
  exit 1
fi

echo "=== [Phase 0.1] Freeing GPU VRAM (stopping vllm/app if running) ==="
${COMPOSE} --profile duel stop vllm app 2>/dev/null || true

echo "=== [Phase 0.2] Starting llamaindex/OCRia-1 (Q8_0) GPU OCR Server ==="
${COMPOSE} --profile ocr up -d ocria-vlm

echo "=== [Phase 0.3] Waiting for ocria-vlm (:8095) & Running OCRia-1 -> Chunk -> BGE-M3 -> FAISS + BM25s ==="
CONTAINER_KB="/app/${KB_DIR#./}"
${COMPOSE} run --rm app bash -c "
  set -e
  echo 'Waiting for http://ocria-vlm:8095/health ...'
  for i in \$(seq 1 90); do
    if curl -sf http://ocria-vlm:8095/health >/dev/null 2>&1; then
      echo '  ocria-vlm ready!'
      break
    fi
    if [ \"\$i\" -eq 90 ]; then
      echo 'ERROR: ocria-vlm did not become ready within 180s' >&2
      exit 1
    fi
    sleep 2
  done
  indrag ingest '${CONTAINER_KB}' --parser ocria_vlm --ocria-vlm-url http://ocria-vlm:8095/v1
"

echo "=== [Phase 0.4] Stopping ocria-vlm to free 100% GPU VRAM for Live Match ==="
${COMPOSE} --profile ocr stop ocria-vlm
${COMPOSE} --profile ocr rm -f ocria-vlm

echo "=== [Phase 1-3] Launching Live Duel Stack (vLLM Qwen3-4B BF16 + BGE-M3 + Reranker + UI) ==="
${COMPOSE} --profile duel up -d vllm app

echo ""
echo "====================================================================="
echo " READY FOR 90s LIVE DUELS!"
echo "   Live Duel Console : http://127.0.0.1:8080"
echo "   Inference Total   : 5.158B <= 7.00B (100% offline, 0 swaps)"
echo "   Index Directory   : ./data/index_live_match"
echo "====================================================================="
