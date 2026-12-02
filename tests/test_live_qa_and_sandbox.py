"""Unit & integration tests for SafePythonSandbox, LiveQASolver, and BTC 7B Inference Cap Audit."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.compliance_audit import run_compliance_audit
from indrag.config import Settings
from indrag.llm.client import LLMResponse
from indrag.pipeline import IndustrialRAGPipeline
from indrag.solver.live_qa_solver import LiveQARequest, detect_question_type, extract_python_block
from indrag.solver.python_sandbox import (
    SafePythonSandbox,
    crc_check_mod2,
    crc_mod2,
    ethernet_efficiency,
    hamming_dist,
)


def test_domain_math_helpers_match_textbook_exact() -> None:
    # Hoang Minh Son p.89 worked CRC example: I=110101, G=1011 -> R=111, D=110101111
    res = crc_mod2("110101", "1011")
    assert res["remainder"] == "111"
    assert res["transmitted"] == "110101111"
    assert crc_check_mod2("110101111", "1011")["valid"] is True
    assert crc_check_mod2("110101110", "1011")["valid"] is False
    assert hamming_dist("10110", "11100") == 2
    eff = ethernet_efficiency(v_bps=10e6, length_m=500.0, frame_bits=512.0)
    assert 0.7 < eff < 0.85


def test_python_sandbox_executes_safe_math_and_blocks_escapes() -> None:
    sb = SafePythonSandbox(max_steps=1000)

    ok = sb.execute("res = crc_mod2('110101', '1011')\nprint(res['remainder'], res['transmitted'])")
    assert ok.success is True
    assert ok.stdout == "111 110101111"

    # Blocks dangerous imports, dunders, and infinite loops
    for bad in (
        "import os\nprint(os.listdir('.'))",
        "open('/etc/passwd').read()",
        "().__class__.__bases__[0].__subclasses__()",
        "while True:\n    pass",
        "print(2 ** 999999)",
    ):
        res = sb.execute(bad)
        assert res.success is False, f"Sandbox should reject: {bad}"


def test_question_type_detection_covers_all_btc_formats() -> None:
    assert detect_question_type("Tính phần dư CRC khi I = 110101 và G = 1011") == "calculation"
    assert detect_question_type("Chọn các đáp án đúng về PROFIBUS-DP:\nA. NRZ\nB. Manchester") == "multi_select"
    assert detect_question_type("Nhận định sau Đúng hay Sai: AS-i cần trở đầu cuối 120 Ohm?") == "true_false"
    assert detect_question_type("Chuẩn nào dùng cáp xoắn?\nA. 10BASE-T\nB. 10BASE2") == "single_choice"
    assert detect_question_type("PROFIBUS 500 kbit/s chiều dài tối đa bao nhiêu?") == "freeform"
    assert extract_python_block("Here:\n```python\nprint(42)\n```") == "print(42)"


@pytest.mark.asyncio
async def test_live_qa_solver_runs_python_pot_and_self_repair(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "crc.md").write_text(
        "# CRC\nVí dụ: I = 110101, G = 1011 (x^3 + x + 1). Phần dư R = 111, D = 110101111.\n",
        encoding="utf-8",
    )

    class StubLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages, **_kwargs) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                # First call returns a deliberate bug to prove 1-round self-repair works
                return LLMResponse(text="```python\nprint(crc_mod2('110101', ))\n```", latency_ms=10.0)
            if self.calls == 2:
                return LLMResponse(
                    text="```python\nr = crc_mod2('110101', '1011')\nprint(f\"R={r['remainder']}, D={r['transmitted']}\")\n```",
                    latency_ms=12.0,
                )
            return LLMResponse(text="Phần dư **R = 111**, chuỗi truyền **D = 110101111** [tr.1].", latency_ms=8.0)

    cfg = Settings(
        index_dir=tmp_path / "idx",
        embedding_backend="hash",
        reranker_backend="none",
        llm_backend="mock",
    )
    pipe = IndustrialRAGPipeline(cfg, llm=StubLLM())  # type: ignore[arg-type]
    await pipe.ingest_directory(kb)
    resp = await pipe.ask_live(LiveQARequest(prompt="Tính phần dư CRC khi I = 110101, G = 1011"))
    assert resp.mode_used == "python_pot_verified"
    assert resp.python_verified is True
    assert "110101111" in (resp.python_output or "")
    assert "110101111" in resp.answer


def test_total_inference_param_cap_audit_enforces_btc_ruling() -> None:
    root = Path(__file__).resolve().parents[1]
    # Champion A: BGE-M3 (0.568B) + BGE-Reranker-v2-m3 (0.568B) + Qwen3-4B (4.022B) = 5.158B <= 7.0B
    ok_cfg = Settings(
        offline_only=True,
        embedding_backend="bge_m3",
        embedding_model="BAAI/bge-m3",
        reranker_backend="torch_cross_encoder",
        reranker_model="BAAI/bge-reranker-v2-m3",
        llm_model="Qwen/Qwen3-4B-Instruct-2507",
        llm_declared_params_b=4.0,
    )
    rep_ok = run_compliance_audit(root, settings=ok_cfg)
    assert rep_ok.passed is True
    cap_chk = next(c for c in rep_ok.checks if c.name == "total_inference_param_cap_7b")
    assert "TOTAL=5.158B" in cap_chk.detail

    # Adding a separate 2.0B deep LLM pushes total inference to 7.158B > 7.0B -> MUST FAIL!
    bad_cfg = Settings(
        offline_only=True,
        embedding_backend="bge_m3",
        embedding_model="BAAI/bge-m3",
        reranker_backend="torch_cross_encoder",
        reranker_model="BAAI/bge-reranker-v2-m3",
        llm_model="Qwen/Qwen3-4B-Instruct-2507",
        llm_declared_params_b=4.0,
        deep_llm_model="LiquidAI/d1-2B",
        deep_llm_declared_params_b=2.0,
    )
    rep_bad = run_compliance_audit(root, settings=bad_cfg)
    assert rep_bad.passed is False


def test_live_duel_harness_strict_grading() -> None:
    from harness.live_duel_harness import LiveDuelCase, grade_live_duel_answer

    case = LiveDuelCase(
        id="D01",
        category="table_lookup",
        prompt="Ngưỡng logic 1 của RS-232?",
        must_match_all=[r"-\s*3\s*V"],
        must_not_match=[r"\+\s*3\s*V"],
        require_python_verified=False,
    )
    ok, fails = grade_live_duel_answer(case, "Ngưỡng logic 1 của RS-232 là **-3V** [tr.102].", python_verified=False)
    assert ok is True and fails == []

    bad, fails2 = grade_live_duel_answer(case, "Ngưỡng logic 1 là +3V.", python_verified=False)
    assert bad is False and len(fails2) == 2

    calc_case = LiveDuelCase(
        id="D02",
        category="calculation",
        prompt="Tính CRC I=101101 G=1101",
        must_match_all=[r"101101\d{3}"],
        require_python_verified=True,
    )
    bad_unverified, fails3 = grade_live_duel_answer(calc_case, "D = 101101010", python_verified=False)
    assert bad_unverified is False and "PYTHON_NOT_VERIFIED" in fails3
