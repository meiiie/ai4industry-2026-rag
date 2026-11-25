"""End-to-end tests for ingestion, hybrid retrieval, adaptive MCQ solver, and FastAPI endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from harness.build_dev_dataset import build_all
from harness.evaluator import load_mcq_dataset, run_evaluation
from indrag.api import server
from indrag.config import Settings
from indrag.pipeline import IndustrialRAGPipeline


@pytest.mark.asyncio
async def test_full_pipeline_ingest_and_eval_mock_fast(tmp_path: Path) -> None:
    build_all(tmp_path)
    cfg = Settings(
        index_dir=tmp_path / "index",
        parser_backend="auto",
        liteparse_ocr_backend="ocria-nano",
        embedding_backend="hash",
        reranker_backend="none",
        llm_backend="mock",
        llm_declared_params_b=4.0,
        offline_only=True,
    )
    pipe = IndustrialRAGPipeline(cfg)
    stats = await pipe.ingest_directory(tmp_path / "data" / "kb_sample")
    assert stats.files_processed == 4
    assert stats.child_chunks >= 10
    assert any("liteparse" in k for k in stats.parsers_used)

    report, preds = await run_evaluation(
        pipe,
        tmp_path / "data" / "eval_sample" / "dev_benchmark.jsonl",
        config_name="unit_smoke",
        out_dir=tmp_path / "out",
    )
    assert report.total_questions == 24
    assert report.parseable_rate == 1.0
    assert report.error_count == 0
    assert report.retrieval_recall_at_k is not None and report.retrieval_recall_at_k >= 0.80
    assert len(preds) == 24


def test_fastapi_endpoints_with_mock_pipeline(tmp_path: Path) -> None:
    import asyncio

    build_all(tmp_path)
    cfg = Settings(
        index_dir=tmp_path / "index",
        embedding_backend="hash",
        reranker_backend="none",
        llm_backend="mock",
        llm_declared_params_b=4.0,
    )
    pipe = IndustrialRAGPipeline(cfg)
    asyncio.run(pipe.ingest_directory(tmp_path / "data" / "kb_sample"))
    pipe.load_index()
    server._pipeline = pipe

    client = TestClient(server.app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["offline_only"] is True
    assert r_health.json()["index_loaded"] is True

    r_dash = client.get("/")
    assert r_dash.status_code == 200
    assert "AI4Industry 2026" in r_dash.text

    questions = load_mcq_dataset(tmp_path / "data" / "eval_sample" / "dev_benchmark.jsonl")
    r_solve = client.post("/api/v1/solve", json=questions[0].model_dump())
    assert r_solve.status_code == 200
    body = r_solve.json()
    assert body["predicted_answer"] in ("A", "B", "C", "D")
    assert len(body["retrieved_chunks"]) >= 1


def test_multimodal_question_image_encoding(tmp_path: Path) -> None:
    from indrag.schemas import MCQQuestion
    from indrag.solver.prompts import build_fast_messages

    # Create tiny valid 1x1 PNG file
    img = tmp_path / "topology.png"
    img.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    )
    mcq = MCQQuestion(
        id="IMG-1",
        question="Quan sát sơ đồ mạng bên dưới, cổng nào đang bị STP chặn?",
        options={"A": "Fa0/1", "B": "Fa0/2", "C": "Gi0/1", "D": "Gi0/2"},
        image_paths=[str(img)],
    )
    msgs = build_fast_messages(mcq, "[1] STP chọn cổng chi phí thấp nhất.")
    user_content = msgs[1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0]["type"] == "text"
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_crag_relevance_filter_drops_low_score_distractors(tmp_path: Path) -> None:
    import asyncio

    from indrag.schemas import MCQQuestion

    build_all(tmp_path)
    cfg = Settings(
        index_dir=tmp_path / "index",
        embedding_backend="hash",
        reranker_backend="none",
        llm_backend="mock",
        llm_declared_params_b=4.0,
        enable_relevance_filter=True,
        min_dense_score=0.95,
        min_bm25_score=50.0,
    )
    pipe = IndustrialRAGPipeline(cfg)
    asyncio.run(pipe.ingest_directory(tmp_path / "data" / "kb_sample"))
    pipe.load_index()
    assert pipe.retriever is not None

    # Completely out-of-KB question should have distractors dropped by CRAG threshold
    out_of_kb = MCQQuestion(
        id="OOKB-1",
        question="Thủ đô của quốc gia Iceland là thành phố nào?",
        options={"A": "Oslo", "B": "Reykjavik", "C": "Helsinki", "D": "Stockholm"},
    )
    ret = pipe.retriever.retrieve_for_mcq(out_of_kb, mode="hybrid", use_reranker=False)
    assert ret.chunks == []
    assert ret.context_text == ""


def test_systemone_decision_reranker_modes() -> None:
    import json

    import httpx

    from indrag.retrieval.reranker import SystemOneDecisionReranker, create_reranker

    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        qs = body["questions"]
        if "rel" in qs:
            # Pairwise: score high only if "Illegal Data Address" appears in the passage section
            sc = 0.94 if "Illegal Data Address" in body["state"] else 0.08
            return httpx.Response(200, json={"answers": {"rel": {"type": "noul", "noul": sc}}})
        # Fan-out: return distinct calibrated scores for each passage key
        answers = {}
        for k in qs:
            idx = int(k[1:])
            answers[k] = {"type": "noul", "noul": 0.85 if idx == 1 else (0.55 if idx == 0 else 0.10)}
        return httpx.Response(200, json={"answers": answers})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    docs = ["OSPF hello timer 10s", "Modbus 0x02 Illegal Data Address", "Unrelated printer jam"]

    # 1. Fan-out: 1 forward pass for all docs
    calls.clear()
    r_fan = SystemOneDecisionReranker("http://127.0.0.1:8089", mode="fanout", client=client)
    s_fan = r_fan.score("Lỗi Modbus 0x02?", docs)
    assert len(calls) == 1
    assert s_fan == [0.55, 0.85, 0.10]

    # 2. Pairwise: N forward passes, sharper separation
    calls.clear()
    r_pair = SystemOneDecisionReranker("http://127.0.0.1:8089", mode="pairwise", client=client)
    s_pair = r_pair.score("Lỗi Modbus 0x02?", docs)
    assert len(calls) == 3
    assert s_pair == [0.08, 0.94, 0.08]

    # 3. Cascade: 1 fan-out + cascade_top_k pairwise refinements
    calls.clear()
    r_cas = SystemOneDecisionReranker("http://127.0.0.1:8089", mode="cascade", cascade_top_k=2, client=client)
    s_cas = r_cas.score("Lỗi Modbus 0x02?", docs)
    assert len(calls) == 3  # 1 fan-out + 2 pairwise
    assert s_cas[1] == 0.94 and s_cas[0] == 0.08 and s_cas[2] == 0.05

    # 4. Factory wiring via Settings
    cfg = Settings(
        reranker_backend="d1_systemone",
        reranker_model="LiquidAI/d1-2B-GGUF",
        reranker_url="http://127.0.0.1:8089",
        d1_rerank_mode="cascade",
        llm_backend="mock",
    )
    rr = create_reranker(cfg)
    assert rr.name == "d1_systemone:cascade:LiquidAI/d1-2B-GGUF"


@pytest.mark.asyncio
async def test_bge_m3_learned_sparse_persistence_and_three_way_fusion(tmp_path: Path) -> None:
    import numpy as np

    from indrag.retrieval.embeddings import BaseEmbedder
    from indrag.schemas import MCQQuestion

    class FakeSparseEmbedder(BaseEmbedder):
        @property
        def supports_sparse(self) -> bool:
            return True

        @property
        def model_name(self) -> str:
            return "fake-bge-m3"

        def _vecs(self, texts):
            return np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)

        def embed_documents(self, texts):
            return self._vecs(texts)

        def embed_queries(self, texts):
            return self._vecs(texts)

        def embed_with_sparse(self, texts, *, is_query: bool = False):
            sparse = []
            for t in texts:
                low = t.lower()
                w = {}
                if "modbus" in low or "0x02" in low:
                    w[101] = 2.5
                if "ospf" in low:
                    w[202] = 2.5
                sparse.append(w)
            return self._vecs(texts), sparse

    build_all(tmp_path)
    cfg = Settings(
        index_dir=tmp_path / "index_sparse",
        embedding_backend="hash",
        reranker_backend="none",
        llm_backend="mock",
        enable_relevance_filter=False,
    )
    pipe = IndustrialRAGPipeline(cfg, embedder=FakeSparseEmbedder())
    await pipe.ingest_directory(tmp_path / "data" / "kb_sample")
    assert (tmp_path / "index_sparse" / "sparse_index.json").exists()

    # Reload cleanly from disk and verify learned sparse index loads and scores
    pipe2 = IndustrialRAGPipeline(cfg, embedder=FakeSparseEmbedder())
    manifest = pipe2.load_index()
    assert manifest["has_learned_sparse"] is True
    assert pipe2.store.has_learned_sparse is True

    q = MCQQuestion(
        id="SP-1",
        question="Mã ngoại lệ Modbus 0x02 là lỗi gì?",
        options={"A": "Illegal Function", "B": "Illegal Data Address", "C": "Timeout", "D": "CRC"},
    )
    out = pipe2.retriever.retrieve_batch([q], mode="hybrid", use_reranker=False)[0]
    assert len(out.chunks) >= 1
    assert any("modbus" in c.doc_title.lower() or "plc" in c.doc_title.lower() for c in out.chunks[:2])


@pytest.mark.asyncio
async def test_d1_multimodal_schematic_route_and_stage2_deep_escalation(tmp_path: Path) -> None:
    import json

    import httpx

    from indrag.llm.client import LLMResponse, LocalLLMClient, solve_diagram_with_d1
    from indrag.llm.confidence_gate import is_complex_question
    from indrag.schemas import MCQQuestion

    # 1. Verify d1-2B multimodal schematic helper parses calibrated probabilities cleanly
    img = tmp_path / "stp.png"
    img.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    )
    seen_payloads: list[dict] = []

    async def mm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "ans": {
                        "type": "choice",
                        "choice": "D",
                        "probabilities": {"A": 0.04, "B": 0.05, "C": 0.06, "D": 0.85},
                        "confidence": 0.85,
                    }
                }
            },
        )

    mcq_img = MCQQuestion(
        id="DIAG-01",
        question="Quan sát sơ đồ STP, cổng nào bị Blocking?",
        options={"A": "Gi0/1 SW-B", "B": "Gi0/1 SW-C", "C": "Fa0/1 SW-B", "D": "Fa0/2 SW-C"},
        image_paths=[str(img)],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(mm_handler)) as mock_c:
        pred, probs, margin, ms = await solve_diagram_with_d1(
            "http://127.0.0.1:8089", mcq_img, "STP chọn Root Port trước.", client=mock_c
        )
    assert pred == "D"
    assert probs["D"] == 0.85
    assert margin == 0.79
    assert ms >= 0.0
    assert seen_payloads[0]["images"][0].startswith("data:image/png;base64,")

    # 2. Verify calculation/code question triggers complex gate & dedicated Stage-2 deep_llm receives tuning params
    calc_mcq = MCQQuestion(
        id="CALC-1",
        question="Cho số nhị phân 110101010 chuyển sang hệ thập lục phân (16) bằng bao nhiêu?",
        options={"A": "1AA", "B": "1AB", "C": "2AA", "D": "1BA"},
    )
    assert is_complex_question(calc_mcq) is True

    deep_calls: list[dict] = []

    class RecordingDeepLLM(LocalLLMClient):
        async def chat(self, messages, **kwargs) -> LLMResponse:
            deep_calls.append(kwargs)
            return LLMResponse(text="110101010_2 = 1 1010 1010 = 0x1AA.\nĐÁP ÁN: A", latency_ms=12.0)

    build_all(tmp_path)
    cfg = Settings(
        index_dir=tmp_path / "index_deep",
        embedding_backend="hash",
        reranker_backend="none",
        llm_backend="mock",
        deep_llm_backend="mock",
        deep_llm_model="LiquidAI/LFM3-1.7B-GGUF",
        deep_llm_declared_params_b=1.7,
        deep_llm_temperature=0.1,
        deep_llm_top_k=50,
        deep_llm_repeat_penalty=1.1,
        deep_llm_enable_thinking=True,
        deep_max_tokens=2048,
        adaptive_deep_enabled=True,
    )
    pipe = IndustrialRAGPipeline(cfg)
    await pipe.ingest_directory(tmp_path / "data" / "kb_sample")
    pipe.load_index()
    pipe._deep_llm = RecordingDeepLLM(cfg, backend_override="mock", model_override="LiquidAI/LFM3-1.7B-GGUF")
    pipe._deep_llm_initialized = True
    pipe._solver = None

    pred_deep = await pipe.solve_one(calc_mcq, force_deep=True)
    assert pred_deep.predicted_answer == "A"
    assert pred_deep.route_taken == "deep_cot"
    assert len(deep_calls) == 1
    assert deep_calls[0]["temperature"] == 0.1
    assert deep_calls[0]["top_k"] == 50
    assert deep_calls[0]["repeat_penalty"] == 1.1
    assert deep_calls[0]["enable_thinking"] is True
    assert deep_calls[0]["max_tokens"] == 2048


def test_unclosed_think_parser_and_vram_release(tmp_path: Path) -> None:
    from indrag.llm.client import extract_choice_letter
    from indrag.retrieval.embeddings import HashEmbedder
    from indrag.retrieval.reranker import NoOpReranker

    # Unclosed <think> must return None so solver safely falls back to Stage-1 fast_choice
    assert extract_choice_letter("<think>Consider option A vs B, wait maybe C...") is None
    assert extract_choice_letter("<think>Let's analyze A and C</think>\nĐáp án: B") == "B"

    unloaded = {"emb": False, "rr": False}

    class TrackEmbedder(HashEmbedder):
        def unload(self) -> None:
            unloaded["emb"] = True

    class TrackReranker(NoOpReranker):
        def unload(self) -> None:
            unloaded["rr"] = True

    cfg = Settings(index_dir=tmp_path / "idx", embedding_backend="hash", reranker_backend="none", llm_backend="mock")
    pipe = IndustrialRAGPipeline(cfg, embedder=TrackEmbedder(), reranker=TrackReranker())
    _ = pipe.retriever  # bind strong refs on retriever too
    pipe.release_retrieval_vram()
    assert unloaded["emb"] is True
    assert unloaded["rr"] is True


def test_load_mcq_dataset_resolves_images_and_counts_fallbacks(tmp_path: Path) -> None:
    import json

    from harness.evaluator import compute_metrics
    from indrag.schemas import MCQPrediction

    img = tmp_path / "diag_01.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    ds = tmp_path / "mixed.jsonl"
    ds.write_text(
        json.dumps(
            {
                "id": "M-1",
                "question": "Quan sat so do mach PLC, ngo ra nao bat?",
                "options": {"A": "Q0.0", "B": "Q0.1", "C": "Q0.2", "D": "Q0.3"},
                "answer": "B",
                "image": "diag_01.png",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    qs = load_mcq_dataset(ds)
    assert len(qs) == 1
    assert qs[0].image_paths == [str(img.resolve())]

    rep = compute_metrics(
        "unit",
        qs,
        [MCQPrediction(id="M-1", predicted_answer="B", route_taken="fallback", total_ms=10.0)],
        wall_time_sec=0.01,
    )
    assert rep.correct == 1
    assert rep.fallback_count == 1





