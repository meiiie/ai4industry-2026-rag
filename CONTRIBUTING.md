# Contributing & Engineering Workflow

This repository follows a structured, benchmark-driven workflow (`AGENTS.md` + `pstack` discipline).

## Setup
```bash
uv venv .venv
uv pip install --python .venv -e ".[dev]"
cp .env.example .env
```

## Before Opening a PR or Pushing to `main`
1. **Lint:** `ruff check src harness tests`
2. **Tests:** `pytest -q` (must pass 100% with zero GPU)
3. **Compliance:**
   ```bash
   indrag audit-offline
   indrag audit-offline --env-file configs/competition_gpu_text.env
   indrag audit-offline --env-file configs/competition_gpu_multimodal.env
   ```
4. **Benchmark Claims:** Prototype new models/backends in gitignored `scratch/` first. Include exact dataset, sample count, `error_count`, `fallback_count`, P50/P95 latency, wall time, and hardware limiter before merging into `src/indrag/`.
5. **Licensing:** Update `THIRD_PARTY_NOTICES.md` whenever introducing a new open-weight model or dependency.
