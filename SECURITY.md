# Security & Offline Isolation Policy

## Strict Air-Gapped / Offline Design
`ai4industry-2026-rag` is designed to operate with **zero external internet access** during evaluation:
1. **Runtime Endpoint Guard (`src/indrag/config.py`):** When `INDRAG_OFFLINE_ONLY=true` (the default), any non-local LLM, embedding, reranker, or multimodal URL raises `OfflineComplianceError` at startup.
2. **Model Parameter Cap Enforcement:** Both declared and regex-inferred LLM parameter sizes are validated against `INDRAG_MAX_MODEL_PARAMS_B=7.0`. Cloud-proxied tags (`*-cloud`) are explicitly rejected.
3. **Container Isolation (`docker-compose.yml`):** All services attach exclusively to `offline_net` with `internal: true`, blocking outbound internet routing at the Docker network layer alongside `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
4. **Automated Static Audit (`indrag audit-offline`):** Scans `src/` for forbidden cloud AI/search SDK imports and verifies license attribution on every CI run.

## Secret Hygiene
- Never commit `.env`, API tokens, Kaggle credentials, or private keys (blocked via `.gitignore` and `.pre-commit-config.yaml`).
- Report security or compliance concerns privately via GitHub Security Advisories or repository issues.
