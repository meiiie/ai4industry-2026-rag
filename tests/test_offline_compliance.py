"""Verify strict offline and <=7B competition compliance guards."""

from pathlib import Path

import pytest

from harness.compliance_audit import run_compliance_audit
from indrag.config import OfflineComplianceError, Settings, is_local_or_internal_url


def test_blocks_external_cloud_endpoints() -> None:
    for bad_url in [
        "https://api.openai.com/v1",
        "https://generativelanguage.googleapis.com/v1beta",
        "https://api.anthropic.com/v1",
        "https://openrouter.ai/api/v1",
        "https://api.serper.dev/search",
    ]:
        assert not is_local_or_internal_url(bad_url)
        with pytest.raises(OfflineComplianceError):
            Settings(offline_only=True, llm_base_url=bad_url)
        with pytest.raises(OfflineComplianceError):
            Settings(offline_only=True, reranker_backend="d1_systemone", reranker_url=bad_url)
        with pytest.raises(OfflineComplianceError):
            Settings(offline_only=True, d1_multimodal_url=bad_url)
        with pytest.raises(OfflineComplianceError):
            Settings(offline_only=True, deep_llm_model="LiquidAI/LFM3-1.7B", deep_llm_base_url=bad_url)


def test_allows_local_and_docker_internal_endpoints() -> None:
    for ok_url in [
        "http://127.0.0.1:11434/v1",
        "http://localhost:8000/v1",
        "http://vllm:8000/v1",
        "http://ollama:11434",
        "http://192.168.1.50:8000/v1",
    ]:
        assert is_local_or_internal_url(ok_url)


def test_blocks_models_over_7b() -> None:
    with pytest.raises(OfflineComplianceError):
        Settings(llm_declared_params_b=8.0)

    with pytest.raises(OfflineComplianceError):
        Settings(llm_model="Qwen/Qwen3-8B", llm_declared_params_b=4.0, llm_backend="vllm")

    with pytest.raises(OfflineComplianceError):
        Settings(llm_model="llama3.1:8b-instruct", llm_declared_params_b=7.0, llm_backend="ollama")

    with pytest.raises(OfflineComplianceError):
        Settings(llm_model="deepseek-v3.1:671b-cloud", llm_declared_params_b=4.0, llm_backend="ollama")

    with pytest.raises(OfflineComplianceError):
        Settings(llm_model="qwen3:4b-cloud", llm_declared_params_b=4.0, llm_backend="ollama")

    ok = Settings(llm_model="qwen3:4b-instruct-2507-q4_K_M", llm_declared_params_b=4.0)
    assert ok.llm_declared_params_b <= 7.0

    with pytest.raises(OfflineComplianceError):
        Settings(deep_llm_model="Qwen/Qwen3-8B", deep_llm_declared_params_b=8.0, deep_llm_backend="vllm")

    ok_deep = Settings(
        llm_model="Qwen/Qwen3-4B-Instruct-2507",
        llm_declared_params_b=4.0,
        deep_llm_model="LiquidAI/LFM3-1.7B-GGUF",
        deep_llm_declared_params_b=1.7,
        deep_llm_backend="openai_compat",
        deep_llm_base_url="http://lfm3:8091/v1",
    )
    assert ok_deep.llm_declared_params_b + ok_deep.deep_llm_declared_params_b <= 7.0


def test_static_compliance_audit_passes() -> None:
    root = Path(__file__).resolve().parents[1]
    report = run_compliance_audit(root)
    failed = [c for c in report.checks if not c.passed]
    assert report.passed, f"Compliance audit failed: {failed}"
