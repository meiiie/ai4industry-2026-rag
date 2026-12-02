"""Strict offline-enforced configuration for AI4Industry Challenge 2026.

Enforces two hard competition invariants at startup:
1. LLM declared parameter budget <= 7.0B (Article 3.2 & Article 7).
2. Strict offline host allowlist when `offline_only=True` — blocks external
   cloud LLM / search endpoints (OpenAI, Google Gemini, Anthropic, OpenRouter,
   Serper, etc.) from ever being contacted during evaluation.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class OfflineComplianceError(RuntimeError):
    """Raised when configuration violates competition offline or <=7B rules."""


_BLOCKED_CLOUD_HOSTS = {
    "api.openai.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "api.anthropic.com",
    "openrouter.ai",
    "integrate.api.nvidia.com",
    "open.bigmodel.cn",
    "api.serper.dev",
    "api.search.brave.com",
    "api.elevenlabs.io",
    "api.groq.com",
    "api.together.xyz",
    "api.deepseek.com",
}

_ALLOWED_LOCAL_HOSTNAMES = {
    "localhost",
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "host.docker.internal",
    "ollama",
    "vllm",
    "llm",
    "d1",
    "lfm3",
    "tei",
    "reranker",
    "embeddings",
    "ocria-vlm",
    "ocria_vlm",
    "app",
    "indrag",
}

# Known model-size regex like "8b", "9b", "14b", "32b", "70b", "72b"
_PARAM_SIZE_PATTERN = re.compile(r"(?:^|[-_:/\s])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_:/\s])")


def is_local_or_internal_url(url: str) -> bool:
    """Return True if URL points strictly to localhost, Docker internal service, or RFC1918 LAN."""
    if not url or not url.strip():
        return True
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if host in _BLOCKED_CLOUD_HOSTS:
        return False
    if host in _ALLOWED_LOCAL_HOSTNAMES:
        return True
    # Single-label docker-compose service names (no dots, alphanumeric/hyphen)
    if "." not in host and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", host):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def infer_params_b_from_model_name(model_name: str) -> float | None:
    """Best-effort parameter-count extraction from model IDs like 'qwen3:4b-instruct'."""
    match = _PARAM_SIZE_PATTERN.search(model_name)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


class Settings(BaseSettings):
    """Application settings loaded from environment / `.env` with INDRAG_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="INDRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Compliance guards ---
    offline_only: bool = True
    max_model_params_b: float = 7.0
    strict_param_check: bool = True

    # --- Paths ---
    data_dir: Path = Path("./data")
    index_dir: Path = Path("./data/index")

    # --- Document Parsing (Phase-0 Preprocessing: OCRia-1 VLM Q8_0 + LiteParse CPU fallback) ---
    # Per BTC ruling (2026-12-02), preprocessing OCR saved into DB does NOT count toward <= 7B cap.
    parser_backend: Literal["ocria_vlm", "liteparse", "pymupdf", "auto"] = "auto"
    liteparse_ocr_backend: Literal["ocria-nano", "tesseract", "none"] = "ocria-nano"
    liteparse_dpi: int = 200
    liteparse_num_workers: int = 4
    ocria_vlm_base_url: str = ""
    ocria_vlm_model: str = "llamaindex/OCRia-1-Q8_0"
    ocria_vlm_concurrency: int = 4
    ocria_vlm_timeout_sec: float = 300.0
    ocria_vlm_max_tokens: int = 3072
    ocria_vlm_force_all_pages: bool = False

    # --- Chunking & Offline Contextual Enrichment ---
    child_chunk_size: int = 700
    child_chunk_overlap: int = 140
    parent_chunk_size: int = 1800
    min_chunk_size: int = 40
    context_enricher_mode: Literal["heuristic", "llm", "none"] = "heuristic"

    # --- Embedding Backend ---
    embedding_backend: Literal["fastembed", "bge_m3", "ollama", "openai_compat", "hash"] = "fastembed"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B-Q"
    embedding_base_url: str = "http://127.0.0.1:11434"
    embedding_batch_size: int = 32
    fastembed_cache_dir: Path | None = None

    # --- Reranker (Cross-Encoder OR Decision Model `/v1/systemone`) ---
    reranker_backend: Literal["fastembed", "torch_cross_encoder", "http_rerank", "d1_systemone", "none"] = "fastembed"
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    reranker_url: str = ""
    d1_rerank_mode: Literal["fanout", "pairwise", "cascade"] = "pairwise"
    d1_cascade_top_k: int = 4

    # --- Retrieval ---
    bm25_top_k: int = 30
    dense_top_k: int = 30
    learned_sparse_top_k: int = 30
    rrf_k: int = 60
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    learned_sparse_weight: float = 0.25
    rrf_top_k: int = 12
    rerank_top_k: int = 6
    rerank_max_chars: int = 900
    use_choice_aware: bool = True
    choice_query_weight: float = 0.35
    use_parent_expansion: bool = True
    max_context_chars: int = 10000
    enable_relevance_filter: bool = True
    min_rerank_score: float = 0.25
    min_dense_score: float = 0.58
    min_bm25_score: float = 8.0

    # --- Local LLM Backend (<=7B) ---
    llm_backend: Literal["ollama", "vllm", "openai_compat", "mock"] = "ollama"
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = "offline-local-key"
    llm_model: str = "qwen3:4b-instruct-2507-q4_K_M"
    llm_declared_params_b: float = 4.0
    llm_temperature: float = 0.0
    llm_timeout_sec: float = 60.0
    llm_concurrency: int = 2
    llm_enable_thinking: bool = False

    # --- Optional Dedicated Stage-2 Deep Escalator (e.g., LFM3-1.7B-Q8_0, <=7B) ---
    deep_llm_backend: Literal["ollama", "vllm", "openai_compat", "mock"] | None = None
    deep_llm_base_url: str = ""
    deep_llm_model: str = ""
    deep_llm_declared_params_b: float = 1.7
    deep_llm_temperature: float = 0.1
    deep_llm_top_k: int = 50
    deep_llm_repeat_penalty: float = 1.1
    deep_llm_enable_thinking: bool = True

    # --- Optional Multimodal Schematic Solver via LiquidAI d1-2B (`/v1/systemone`) ---
    d1_multimodal_url: str = ""

    # --- Adaptive Two-Stage MCQ Solver ---
    # Calibrated on 596-Q Kaggle T4 Marathon: under GBNF/guided_choice 1-token decoding,
    # margin >= 0.97 resolves ~86.5% of items at ~86% acc (~0.4s), while the ~13.5% tail
    # with margin < 0.97 drops to ~42% fast acc and gains +15.5% from Stage-2 Deep CoT.
    adaptive_deep_enabled: bool = True
    logprob_margin_threshold: float = 0.97
    retrieval_confidence_threshold: float = 0.45
    deep_max_tokens: int = 1024
    fast_max_tokens: int = 8

    # --- API Server ---
    api_host: str = "127.0.0.1"
    api_port: int = 8080

    @model_validator(mode="after")
    def _enforce_competition_rules(self) -> "Settings":
        # 1. Enforce <= 7B parameter cap
        if self.llm_declared_params_b > self.max_model_params_b:
            raise OfflineComplianceError(
                f"LLM declared size {self.llm_declared_params_b}B exceeds "
                f"competition limit {self.max_model_params_b}B."
            )
        if self.strict_param_check and self.llm_backend != "mock":
            inferred = infer_params_b_from_model_name(self.llm_model)
            if inferred is not None and inferred > self.max_model_params_b:
                raise OfflineComplianceError(
                    f"Model '{self.llm_model}' infers {inferred}B params, exceeding "
                    f"strict limit {self.max_model_params_b}B."
                )
        if self.deep_llm_model:
            if self.deep_llm_declared_params_b > self.max_model_params_b:
                raise OfflineComplianceError(
                    f"Deep LLM declared size {self.deep_llm_declared_params_b}B exceeds "
                    f"competition limit {self.max_model_params_b}B."
                )
            if self.strict_param_check and self.deep_llm_backend != "mock":
                deep_inf = infer_params_b_from_model_name(self.deep_llm_model)
                if deep_inf is not None and deep_inf > self.max_model_params_b:
                    raise OfflineComplianceError(
                        f"Deep model '{self.deep_llm_model}' infers {deep_inf}B params, exceeding "
                        f"strict limit {self.max_model_params_b}B."
                    )

        # 2. Enforce 100% offline endpoints & forbid cloud-proxied model tags
        if self.offline_only:
            for tag_name, tag_val in (("llm_model", self.llm_model), ("deep_llm_model", self.deep_llm_model)):
                if tag_val and re.search(r"[-_:]cloud\b", tag_val, re.IGNORECASE):
                    raise OfflineComplianceError(
                        f"Offline mode forbids cloud-proxied model tag {tag_name}='{tag_val}'."
                    )
            endpoints = [
                ("llm_base_url", self.llm_base_url),
                ("deep_llm_base_url", self.deep_llm_base_url),
                ("embedding_base_url", self.embedding_base_url),
                ("reranker_url", self.reranker_url),
                ("d1_multimodal_url", self.d1_multimodal_url),
                ("ocria_vlm_base_url", self.ocria_vlm_base_url),
            ]
            for name, url in endpoints:
                if url and not is_local_or_internal_url(url):
                    raise OfflineComplianceError(
                        f"Offline mode forbids external endpoint {name}='{url}'. "
                        "Only localhost, loopback, Docker service names, or RFC1918 LAN allowed."
                    )

        # 3. Validate overlap < chunk size
        if self.child_chunk_overlap >= self.child_chunk_size:
            raise ValueError("child_chunk_overlap must be smaller than child_chunk_size")

        return self


def get_settings(**overrides) -> Settings:
    """Create a validated Settings instance with optional keyword overrides."""
    return Settings(**overrides)
