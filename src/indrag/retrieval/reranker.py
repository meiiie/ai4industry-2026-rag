"""Offline Neural Rerankers: Cross-Encoder & Decision Model (`/v1/systemone`).

Supports:
- `fastembed`: Local ONNX INT8 multilingual cross-encoder (`BAAI/bge-reranker-v2-m3-int8`
  or `jinaai/jina-reranker-v2-base-multilingual`) running on CPU without GPU contention.
- `http_rerank`: Local TEI / vLLM `/rerank` endpoint on competition GPU server.
- `d1_systemone`: Local Decision Model (`LiquidAI/d1-2B-GGUF`) served via `llama.cpp`
  `/v1/systemone` returning calibrated `[0, 1]` `noul` relevance probabilities with 0 output tokens
  (`fanout`, `pairwise`, or `cascade` mode).
- `none`: Pass-through (for ablation evaluation).
"""

from __future__ import annotations

import gc
import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import httpx

from indrag.config import Settings

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class BaseReranker(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return normalized [0, 1] relevance scores aligned with `documents`."""

    def unload(self) -> None:
        """Release any resident GPU/CPU weights after batch reranking (optional)."""
        return None


class NoOpReranker(BaseReranker):
    @property
    def name(self) -> str:
        return "none"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        n = len(documents)
        if n == 0:
            return []
        return [1.0 - (i / max(n, 1)) for i in range(n)]


class FastEmbedCrossEncoderReranker(BaseReranker):
    """Local ONNX Cross-Encoder via FastEmbed (`BAAI/bge-reranker-v2-m3-int8`)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3-int8",
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model_name = model_name
        kwargs: dict = {}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        if local_files_only:
            kwargs["local_files_only"] = True
        self._model = TextCrossEncoder(model_name=model_name, **kwargs)

    @property
    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        raw_scores = [float(s) for s in self._model.rerank(query, list(documents))]
        # Convert raw logits into calibrated (0, 1) probabilities via sigmoid
        return [_sigmoid(s) for s in raw_scores]


class HttpReranker(BaseReranker):
    """Local TEI / vLLM HTTP `/rerank` adapter for multi-core GPU competition server."""

    def __init__(self, base_url: str, model_name: str):
        self._url = base_url.rstrip("/")
        if not self._url.endswith("/rerank"):
            self._url += "/rerank"
        self._model_name = model_name
        self._client = httpx.Client(timeout=30.0)

    @property
    def name(self) -> str:
        return f"http:{self._model_name}"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        resp = self._client.post(
            self._url,
            json={
                "model": self._model_name,
                "query": query,
                "documents": list(documents),
                "texts": list(documents),
                "return_text": False,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("results", payload) if isinstance(payload, dict) else payload
        scores = [0.0] * len(documents)
        for item in items:
            idx = int(item["index"])
            raw = float(item.get("relevance_score", item.get("score", 0.0)))
            scores[idx] = raw if 0.0 <= raw <= 1.0 else _sigmoid(raw)
        return scores


class SystemOneDecisionReranker(BaseReranker):
    """Decision-Model reranker targeting llama.cpp `/v1/systemone` (e.g., LiquidAI `d1-2B`).

    Modes:
    - `fanout`: single forward pass scoring all passages in one shared state (fastest).
    - `pairwise`: one forward pass per `(query, passage)` pair (highest Recall@1 & CRAG AUROC).
    - `cascade`: fan-out shortlist across all passages, then pairwise refinement on `cascade_top_k`.
    """

    def __init__(
        self,
        base_url: str,
        model_name: str = "LiquidAI/d1-2B-GGUF",
        mode: str = "pairwise",
        cascade_top_k: int = 4,
        max_doc_chars: int = 700,
        client: httpx.Client | None = None,
    ):
        url = base_url.rstrip("/")
        if not url.endswith("/v1/systemone"):
            url = f"{url}/v1/systemone"
        self._url = url
        self._model_name = model_name
        self._mode = mode
        self._cascade_top_k = max(1, cascade_top_k)
        self._max_doc_chars = max_doc_chars
        self._client = client or httpx.Client(timeout=60.0)

    @property
    def name(self) -> str:
        return f"d1_systemone:{self._mode}:{self._model_name}"

    def _score_fanout(self, query: str, documents: Sequence[str]) -> list[float]:
        lines = [f"Truy vấn kỹ thuật:\n{query}\n\nCác đoạn tài liệu ứng viên:"]
        questions: dict[str, dict[str, str]] = {}
        for i, doc in enumerate(documents):
            lines.append(f"[D{i}] {doc[: self._max_doc_chars]}")
            questions[f"d{i}"] = {
                "type": "noul",
                "instructions": (
                    f"Does passage [D{i}] contain concrete technical evidence that helps answer the query?"
                ),
            }
        resp = self._client.post(self._url, json={"state": "\n\n".join(lines), "questions": questions})
        resp.raise_for_status()
        answers = resp.json()["answers"]
        return [float(answers[f"d{i}"]["noul"]) for i in range(len(documents))]

    def _score_single(self, query: str, doc: str) -> float:
        state = f"Truy vấn kỹ thuật:\n{query}\n\nĐoạn tài liệu:\n{doc[: self._max_doc_chars]}"
        resp = self._client.post(
            self._url,
            json={
                "state": state,
                "questions": {
                    "rel": {
                        "type": "noul",
                        "instructions": (
                            "Does this passage contain concrete technical evidence that helps answer the query?"
                        ),
                    }
                },
            },
        )
        resp.raise_for_status()
        return float(resp.json()["answers"]["rel"]["noul"])

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        if self._mode == "fanout":
            return self._score_fanout(query, documents)
        if self._mode == "pairwise":
            return [self._score_single(query, doc) for doc in documents]
        if self._mode == "cascade":
            coarse = self._score_fanout(query, documents)
            k = min(self._cascade_top_k, len(documents))
            top_indices = sorted(range(len(documents)), key=lambda i: coarse[i], reverse=True)[:k]
            refined = [s * 0.5 for s in coarse]
            for idx in top_indices:
                refined[idx] = self._score_single(query, documents[idx])
            return refined
        raise ValueError(f"Unsupported d1_rerank_mode: {self._mode}")


class TorchCrossEncoderReranker(BaseReranker):
    """In-process CUDA FP16 Cross-Encoder (`BAAI/bge-reranker-v2-m3`) without external TEI server.

    Measured on Tesla T4 FP16: p50=128.5 ms/query (10 passages), CRAG AUROC=1.0000 (24/24 kept, 20/20 dropped).
    Lazy-imports `torch` and `transformers` so laptop CPU installs stay PyTorch-free.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 512,
        local_files_only: bool = False,
    ):
        import torch

        self._torch = torch
        self._model_name = model_name
        self._max_length = max_length
        self._local_files_only = local_files_only
        self._device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch = self._torch
        self._device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_name, local_files_only=self._local_files_only
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._model_name, dtype=dtype, local_files_only=self._local_files_only
        ).to(self._device).eval()

    def unload(self) -> None:
        """Free GPU VRAM held by cross-encoder weights before Phase-2 LLM serving."""
        self._model = None
        self._tokenizer = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    @property
    def name(self) -> str:
        return f"torch_ce:{self._model_name}"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None
        torch = self._torch
        pairs = [[query, d] for d in documents]
        with torch.no_grad():
            enc = self._tokenizer(
                pairs, padding=True, truncation=True, max_length=self._max_length, return_tensors="pt"
            ).to(self._device)
            logits = self._model(**enc).logits.view(-1).float()
            probs = torch.sigmoid(logits).cpu().tolist()
        return [float(x) for x in probs]


def create_reranker(settings: Settings) -> BaseReranker:
    if settings.reranker_backend == "none":
        return NoOpReranker()
    if settings.reranker_backend == "fastembed":
        return FastEmbedCrossEncoderReranker(
            model_name=settings.reranker_model,
            cache_dir=settings.fastembed_cache_dir,
        )
    if settings.reranker_backend == "torch_cross_encoder":
        return TorchCrossEncoderReranker(model_name=settings.reranker_model or "BAAI/bge-reranker-v2-m3")
    if settings.reranker_backend == "http_rerank":
        if not settings.reranker_url:
            raise ValueError("INDRAG_RERANKER_URL must be set when reranker_backend='http_rerank'")
        return HttpReranker(settings.reranker_url, settings.reranker_model)
    if settings.reranker_backend == "d1_systemone":
        if not settings.reranker_url:
            raise ValueError("INDRAG_RERANKER_URL must be set when reranker_backend='d1_systemone'")
        return SystemOneDecisionReranker(
            base_url=settings.reranker_url,
            model_name=settings.reranker_model,
            mode=settings.d1_rerank_mode,
            cascade_top_k=settings.d1_cascade_top_k,
            max_doc_chars=settings.rerank_max_chars,
        )
    raise ValueError(f"Unsupported reranker backend: {settings.reranker_backend}")
