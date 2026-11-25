# LLM & Solver Subsystem (`src/indrag/llm/`, `src/indrag/solver/`)

## Ownership
- `llm/client.py`: zero-LangChain `AsyncOpenAI` local client with runtime offline host check, `<think>...</think>` stripping, exact `logprobs`, vLLM `guided_choice`, llama.cpp GBNF `grammar`, and multimodal image payload forwarding.
- `llm/confidence_gate.py`: margin & retrieval-confidence routing between Fast-Logprob (1 token) and Deep-CoT verification.
- `solver/prompts.py`: CRAG context-aware Vietnamese prompts + base64 `image_url` encoder for diagram questions (`MCQQuestion.image_paths`).
- `solver/mcq_solver.py`: adaptive two-stage MCQ solver supporting `precomputed_retrieval`.

## Local Invariants & Gotchas
- **Model selection reality (verified on Tesla T4 Q8_0 across 596-Q Hard Marathon):**
  - **Primary Fast + Shared Deep solver (CHAMPION):** `Qwen3-4B-Instruct-2507-Q8_0` (`4.0B <= 7B`, Apache-2.0). Calibrated adaptive gate (`INDRAG_LOGPROB_MARGIN_THRESHOLD=0.97`, `INDRAG_DEEP_MAX_TOKENS=1024`) resolves ~86.5% of questions on Fast path (`~0.4s`, ~86% acc) and escalates the ~13.5% uncertain tail (`margin < 0.97`, ~42% fast acc) to Shared `Qwen3-4B` Deep CoT (+15.5% gain on escalated slice -> **82.21% = 490/596**, `8.9 min` E2E on single T4, `0` errors, only `3.6%` fallbacks).
  - **`LFM3-1.7B-Q8_0` (tuned thinking):** Optional Stage-2 escalator (`--profile lfm3`), but on the exact same 84 escalated hard questions (`margin < 0.98`) it trailed Shared `Qwen3-4B` CoT overall (`81.54%` vs `82.05%`), ran 1.71x slower (`15.2 min` vs `8.9 min`), and hit `40.5%` (34/84) unclosed-`<think>` fallbacks (only edging +1 question on VMLU Vietnamese). Keep disabled by default; `Qwen3-4B` Shared CoT is the locked Champion.
  - **Multimodal schematic solver:** Prefer `LiquidAI/d1-2B-Q8_0 + mmproj` (`/v1/systemone` `choice`: `91.7% = 11/12` VI industrial schematics in `222 ms/img`, 0 output tokens) over `LFM3-VL-2B-Q8_0` (`75.0% = 9/12` in `19.9s/img`, heavy over-thinking fallbacks).
- **Never trust raw free-text parsing alone:** Always keep constrained decoding (`logprobs` / `guided_choice` / `grammar`) on Fast path, unclosed-`<think>` rejection in `extract_choice_letter` (safe fallback to Stage-1 `fast_choice`), and deterministic answer extraction with zero crash on Deep path.
- **Single-GPU VRAM handoff:** Always call `pipeline.release_retrieval_vram()` after Phase-1 batch retrieval (automatic inside `solve_batch(two_phase=True)`) before serving LLM inference; verified 9.15 GB peak VRAM for `Qwen3-4B-Q8_0 + d1-2B-Q8_0` on a single 15 GB T4.
- **Multimodal readiness:** Keep `MCQQuestion.image_paths` intact so diagram questions switch seamlessly to a `<= 7B` VLM if BTC includes schematics on `01/12/2026`.

## Verify
```powershell
.venv\Scripts\pytest.exe tests/test_offline_compliance.py tests/test_end_to_end.py -v
```
