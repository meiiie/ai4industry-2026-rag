---
paths:
  - "harness/**/*.py"
---

# Benchmarking Discipline (`pstack`)

- Follow `.agents/skills/benchmark-checklist/SKILL.md` and `.agents/skills/principle-explain-the-number/SKILL.md`.
- Record error count (`error_count`), fallback count, P50/P95 latency, and hardware limiter in every report JSON.
- Confirm timed work actually executed inside the timed region (verify non-empty outputs and score distributions, not empty/fallback fast paths).
- Run alternating trials or report explicit run count + variance when comparing two backends close in latency.
