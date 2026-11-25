## Summary

<!-- Describe what changed and why. -->

## Type of Change
- [ ] Pipeline / Retrieval / Solver improvement
- [ ] Benchmark or Evaluation Harness update
- [ ] Competition configuration or Docker update
- [ ] Bug fix / Refactoring / Documentation

## Verification Checklist
- [ ] `ruff check src harness tests` passes cleanly
- [ ] `pytest -q` passes with 0 failures
- [ ] `indrag audit-offline` passes 6/6 on default + competition presets
- [ ] Zero cloud SDKs, zero external API hosts, `<= 7.0B` LLM budget preserved
- [ ] If reporting speed/accuracy changes: dataset, sample size, `error_count`, `fallback_count`, P50/P95 latency, and hardware limiter are included
- [ ] `THIRD_PARTY_NOTICES.md` updated if any new model or dependency was added
