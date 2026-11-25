# Competition Operations Runbook (AI4Industry Challenge 2026)

Step-by-step execution checklist for **Public Set Release (`01/12/2026`)**, **Checkpoint (`07-10/12/2026`)**, **Official Competition (`12-13/12/2026`)**, and **Jury Defense (`18-19/12/2026`)**.

---

## 1. Pre-Competition Checklist (Before `01/12/2026`)

1. Confirm BTC server GPU VRAM and parameter counting interpretation (`thuytt@fit-haui.edu.vn` / `AI4Industry@haui.edu.vn`):
   - Note: even under the strictest summed-model interpretation, Preset A is `5.14B <= 7.0B` and Preset B is `6.57B <= 7.0B`.
2. Pre-download offline model artifacts onto the deployment drive:
   - `lit models pull ocria-nano` (~70 MB CPU OCR weights)
   - `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` (Hugging Face snapshot)
   - `Qwen/Qwen3-4B-Instruct-2507` (FP16/AWQ for vLLM, or `Qwen3-4B-Instruct-2507-Q8_0.gguf` for `llama.cpp`)
   - `LiquidAI/d1-2B-Q8_0.gguf` + `mmproj-d1-2B-Q8_0.gguf` (if BTC set includes schematic diagrams)
3. Pre-verify zero-network readiness:
   ```bash
   indrag audit-offline --env-file configs/competition_gpu_text.env
   indrag audit-offline --env-file configs/competition_gpu_multimodal.env
   pytest -q
   ```

---

## 2. Day-0 Execution on BTC Public / Private Set

### Step 1: Select Preset Based on BTC Question Format
- **Text-only MCQs (fastest, 128 ms rerank, AUROC 1.0000):**
  ```bash
  cp configs/competition_gpu_text.env .env
  docker compose --profile vllm up -d
  ```
- **MCQs with schematic PNGs / diagrams (`d1-2B + mmproj` Path 0):**
  ```bash
  cp configs/competition_gpu_multimodal.env .env
  docker compose --profile vllm --profile d1 up -d
  ```

### Step 2: Run Compliance Audit (Mandatory Gate)
```bash
indrag audit-offline
```
Confirm **6/6 PASS** before ingesting or evaluating.

### Step 3: Ingest BTC Knowledge Base (Run Once)
```bash
indrag ingest /path/to/btc_kb_docs --index ./data/index_competition
```
- `LiteParse + OCRia-nano-1` streams large PDFs in 25-page batches on CPU (0 VRAM).
- Builds `index.faiss`, `store.sqlite`, `sparse_index.json` (BGE-M3 Vietnamese learned sparse), and `bm25s/`.

### Step 4: Evaluate / Solve BTC MCQ Set
- **Labeled Public Set (returns accuracy, Recall@K, MRR, P50/P95 latency, fallback count, and predictions CSV):**
  ```bash
  indrag eval /path/to/btc_public.jsonl --index ./data/index_competition --out-dir ./results/btc_public
  ```
- **Unlabeled Private Competition Set (writes crash-resilient `.checkpoint.jsonl` + final submission CSV):**
  ```bash
  indrag solve /path/to/btc_private.jsonl --index ./data/index_competition --out ./results/submission.csv
  ```

### Step 5: Launch Jury Evidence Inspector (Defense Demo)
```bash
indrag serve --host 0.0.0.0 --port 8080
```
Open `http://localhost:8080` to inspect live cited evidence chunks, CRAG scores, confidence margin, and Fast vs Deep routing per question.

---

## 3. Troubleshooting Quick Matrix

| Symptom | Root Cause | Immediate Fix |
|---|---|---|
| Slow first query (~35s) on `llama-server` | One-time CUDA PTX JIT compilation on SM 75 T4 | Send 1 tiny warmup request before timed run; subsequent prompts run >1,000 tok/s |
| OOM on 16 GB GPU during Phase 2 | PyTorch retrieval weights still resident or `vllm` `--gpu-memory-utilization` too high | Confirm `two_phase=True` (auto-calls `release_retrieval_vram()`); set `VLLM_GPU_MEM_UTIL=0.60` when co-hosting `d1-2B` |
| Rust OOM while parsing >200-page PDF | Too many LiteParse workers | Keep `INDRAG_LITEPARSE_NUM_WORKERS=2` and `INDRAG_LITEPARSE_DPI=150` |
| High latency on Stage 2 (>25% escalation) | Noisy retrieval or overly tight margin cap | Check `route_counts` in report JSON; keep `INDRAG_LOGPROB_MARGIN_THRESHOLD=0.97` (13-15% escalation target) |
| `OfflineComplianceError` at startup | Non-local endpoint or `>7B` model tag in `.env` | Inspect `INDRAG_LLM_BASE_URL` / `INDRAG_LLM_MODEL` and re-run `indrag audit-offline` |
