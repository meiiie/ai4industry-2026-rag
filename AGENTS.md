# AGENTS.md - ai4industry-2026-rag

Offline RAG + `<= 7B` LLM pipeline for **AI4Industry Challenge 2026** (HaUI / FISU Vietnam): industrial troubleshooting MCQs across Networking, Hardware/OS, PLC/SCADA, OT Cybersecurity, and technical schematic diagrams.

## Working Protocol (`pstack`)
All engineering, architecture, and benchmarking work follows **pstack** (optional local sync into gitignored `.agents/skills/` from `cursor/plugins/pstack`):
- **Before changing interfaces or adding backends:** sketch data shapes and ownership first (`architect`).
- **Before adopting a new model or backend:** prototype cheaply in gitignored `scratch/` (`prototype.md`).
- **Before reporting any latency, accuracy, or speedup number:** vet every measurement against `benchmark-checklist` (claim, limiter, fair tuning, error count, fallback count, repeatability, end-to-end share, work confirmation).
- **Core principles:** `principle-attack-the-premise`, `principle-explain-the-number`, `principle-prove-it-works`, `principle-foundational-thinking`, `principle-laziness-protocol`, `principle-encode-lessons-in-structure`, `principle-guard-the-context-window`.

## Repository Map (Single Owner per Subsystem)

| Directory | Owns | Subsystem Guide |
| :--- | :--- | :--- |
| `src/indrag/config.py`, `schemas.py`, `pipeline.py` | Settings, strict `OfflineComplianceError` runtime guard, typed MCQ/chunk schemas, Two-Phase orchestration & `release_retrieval_vram()` | Root (this file) |
| `src/indrag/ingestion/` | `ParserRouter`, `PageTriage`, batched `LiteParse + OCRia-nano-1` (25p/batch), table-atomic Parent-Child chunker | [ingestion/AGENTS.md](src/indrag/ingestion/AGENTS.md) |
| `src/indrag/retrieval/` | `IndustrialTokenizer`, `BM25s`, FAISS+SQLite+Sparse `LocalVectorStore`, `BGEM3TorchEmbedder`, `TorchCrossEncoderReranker`, `SystemOneDecisionReranker`, `CRAG` filter | [retrieval/AGENTS.md](src/indrag/retrieval/AGENTS.md) |
| `src/indrag/llm/`, `src/indrag/solver/` | Zero-LangChain `AsyncOpenAI` local client, exact token `logprobs`, vLLM `guided_choice`, llama.cpp GBNF grammar, unclosed-`<think>` guard, Adaptive Fast/Deep solver, `d1` multimodal Path 0 | [solver/AGENTS.md](src/indrag/solver/AGENTS.md) |
| `src/indrag/api/`, `cli.py` | FastAPI `/api/v1/solve`, `/health`, Vietnamese Jury Evidence Inspector (`dashboard.html`), `indrag` CLI | Root |
| `harness/` | Evaluator (text + multimodal + fallback tracking), 6-config ablation runner, 6-check offline compliance audit, public benchmark fetchers | [harness/AGENTS.md](harness/AGENTS.md) |
| `docs/` | Architecture spec, verified benchmark archive, and Competition Day runbook | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| `tests/` | Zero-GPU deterministic unit & integration suite (18 tests) | Root |

## Verification Commands

```bash
# 1. Lint check (Ruff)
ruff check src harness tests

# 2. Full zero-GPU unit & integration suite (~6s)
pytest -q

# 3. Mandatory 6-check competition compliance audit (default + both GPU presets)
indrag audit-offline
indrag audit-offline --env-file configs/competition_gpu_text.env
indrag audit-offline --env-file configs/competition_gpu_multimodal.env

# 4. Ingest sample KB and run 6-config ablation
indrag ingest ./data/kb_sample --index ./data/index
indrag ablation ./data/eval_sample/dev_benchmark.jsonl --index ./data/index --out-dir ./results/ablation_check

# 5. Validate offline Docker Compose profiles
docker compose --profile vllm --profile d1 --profile lfm3 config --quiet
```

## Hard Competition Invariants (Never Violate)
1. **100% Offline:** `INDRAG_OFFLINE_ONLY=true`. Zero cloud API hosts, zero web search imports (`ddgs`, `tavily`, `serpapi`, `openai.com`, `googleapis.com`), Docker network `internal: true`.
2. **Model Parameter Cap (`<= 7.0B`):** `INDRAG_MAX_MODEL_PARAMS_B=7.0`. Both declared and name-inferred parameter counts are validated in `config.py`.
3. **License & Originality:** Zero AGPL carryover, zero legacy branding in runtime code. Keep `THIRD_PARTY_NOTICES.md` current for every adopted model or dependency.
4. **Hardware & Calibration Invariants (Verified on Single 15 GB Tesla T4):**
   - Always use Two-Phase Batching (`retrieve_batch -> release_retrieval_vram() -> Phase-2 LLM`) to avoid single-GPU VRAM oversubscription (verified `1,823 MiB -> 169 MiB` free handoff; `9.15 GB` peak with `Qwen3-4B-Q8_0 + d1-2B-Q8_0`).
   - Always batch `LiteParse + OCRia-nano-1` by 25 pages (`num_workers=2`) to prevent Rust OOM on 300+ page manuals.
   - Keep calibrated GBNF/guided-choice gate defaults (`INDRAG_LOGPROB_MARGIN_THRESHOLD=0.97`, `INDRAG_DEEP_MAX_TOKENS=1024`) locked in competition presets: resolves ~86.5% on Fast path (~0.43s) and lifts the ~13.5% uncertain tail by `+15.5%`.

## Local Overrides
Put personal machine flags or scratch notes in `AGENTS.local.md`, `CLAUDE.local.md`, or `.env.local` (all gitignored).
