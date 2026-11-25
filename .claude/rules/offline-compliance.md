---
paths:
  - "src/indrag/**/*.py"
  - "Dockerfile"
  - "docker-compose.yml"
---

# Offline & Competition Compliance Rules

- Enforce `offline_only=True` and local-only endpoints (`127.0.0.1`, `localhost`, Docker internal service names).
- Enforce `max_model_params_b <= 7.0` for all generative solver LLMs; validate both declared and name-inferred sizes.
- Never introduce cloud SDKs, web search tools, telemetry beacons, or AGPL dependencies.
- Update `THIRD_PARTY_NOTICES.md` when adding any new model weight family or Python/binary dependency.
- Run `.venv\Scripts\indrag.exe audit-offline` after any config, client, Docker, or dependency change.
