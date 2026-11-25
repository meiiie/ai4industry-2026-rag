# Evaluation & Benchmarking Harness (`harness/`)

## Ownership
- `evaluator.py`: accuracy, per-category accuracy, Recall@K, MRR, P50/P95 latency, `error_count`, `fallback_count`, route breakdown, multimodal `image`/`image_paths` dataset loading, 6-config ablation runner, and crash-isolated JSONL checkpointing.
- `compliance_audit.py`: 6-check offline / `<=7B` / license / AGPL gate (`indrag audit-offline [--env-file ...]`).
- `build_dev_dataset.py`, `fetch_public_benchmarks.py`, `run_full_shootout.py`, `benchmark_models.py`: reproducible dataset builders and shootout drivers.

## Benchmarking Rules (`pstack/benchmark-checklist`)
1. State the decision claim and expected hardware limiter BEFORE running any benchmark.
2. Always report: exact dataset, sample count, `error_count`, `fallback_count`, parseable rate, P50/P95 latency, wall time, and peak VRAM.
3. Never compare an untuned side against a tuned side and call a winner.
4. Put throwaway prototype scripts in `scratch/` (gitignored); never pollute `src/indrag/` until a prototype proves its gain.
5. Preserve verified JSON/JSONL benchmark artifacts in `results/` (`shootout_2026/`, `d1_live_e2e/`, `kaggle_t4_shootout_v2/`, `kaggle_champion_marathon_v3/`, `kaggle_champion_marathon_v5/`); never commit multi-MB raw server `.log` traces.

## Verify
```bash
pytest tests/test_offline_compliance.py tests/test_end_to_end.py -v
```
