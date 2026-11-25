"""Zero-LangChain Offline Local LLM Client (<=7B) for Ollama & vLLM.

Adapted from Wiii `wiii_chat_model.py` + `ollama_provider.py` (MIT License) with:
1. Strict offline URL enforcement on construction (blocks any cloud API host).
2. Clean `<think>...</think>` parser (no Wiii English auto-translate trap).
3. Canonical MCQ Option-Logprob Scoring + vLLM `guided_choice=["A","B","C","D"]`.
4. Deterministic `mock` backend for instant offline unit testing.
"""

from __future__ import annotations

import base64
import logging
import math
import mimetypes
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

from indrag.config import OfflineComplianceError, Settings, is_local_or_internal_url
from indrag.schemas import ChoiceLetter, MCQQuestion

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(
    r"(?:đáp\s*án(?:\s*đúng)?|answer|chọn|kết\s*luận|final(?:\s*answer)?)\s*[:：\-]?\s*[\*\[\(`]*\s*([ABCD])\b",
    re.IGNORECASE,
)
_STANDALONE_CHOICE_RE = re.compile(r"^\s*[\*\[\(`]*([ABCD])[\)\]\*\.\:`]*\s*$")
_TRAILING_CHOICE_RE = re.compile(r"\b([ABCD])\b(?=[^ABCD]*$)")

CHOICES: tuple[ChoiceLetter, ...] = ("A", "B", "C", "D")


def strip_thinking_tags(text: str) -> tuple[str, str]:
    """Separate `<think>...</think>` reasoning (including unclosed `<think>`) from visible answer."""
    if not text:
        return "", ""
    thoughts = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(text)]
    visible = _THINK_BLOCK_RE.sub("", text).strip()
    lower = visible.lower()
    if "<think>" in lower:
        idx = lower.index("<think>")
        unclosed = visible[idx + len("<think>") :].strip()
        if unclosed:
            thoughts.append(unclosed)
        visible = visible[:idx].strip()
    return visible, "\n".join(thoughts).strip()


def extract_choice_letter(text: str) -> ChoiceLetter | None:
    """Robustly extract A/B/C/D from model output without fragile regex failures."""
    if not text:
        return None
    visible, thoughts = strip_thinking_tags(text)
    cleaned = visible.strip()
    if not cleaned:
        # If the model ran out of tokens inside <think> with no visible answer, return None
        # so AdaptiveMCQSolver falls back to Stage-1 Fast choice instead of guessing from thoughts.
        if thoughts or "<think>" in text.lower():
            return None
        cleaned = text.strip()

    # 1. Exact single-letter response
    m = _STANDALONE_CHOICE_RE.match(cleaned)
    if m:
        return m.group(1).upper()  # type: ignore[return-value]

    # 2. Explicit answer marker ("Đáp án: B", "Answer: C", "Kết luận: A")
    matches = list(_ANSWER_LINE_RE.finditer(cleaned))
    if matches:
        return matches[-1].group(1).upper()  # type: ignore[return-value]

    # 3. First token is "A." / "B)" / "C:"
    m_head = re.match(r"^\s*[\*\[\(]*([ABCD])[\.\)\]:\s]", cleaned)
    if m_head:
        return m_head.group(1).upper()  # type: ignore[return-value]

    # 4. Last standalone A/B/C/D token in response
    m_tail = _TRAILING_CHOICE_RE.search(cleaned)
    if m_tail:
        return m_tail.group(1).upper()  # type: ignore[return-value]

    return None


@dataclass
class LLMResponse:
    text: str
    reasoning: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    choice_probs: dict[ChoiceLetter, float] = field(default_factory=dict)
    has_logprobs: bool = False


class LocalLLMClient:
    """Async OpenAI-compatible client restricted strictly to local <=7B inference servers."""

    def __init__(
        self,
        settings: Settings,
        *,
        backend_override: str | None = None,
        base_url_override: str | None = None,
        model_override: str | None = None,
    ):
        self.settings = settings
        self.backend = backend_override or settings.llm_backend
        self.base_url = base_url_override or settings.llm_base_url
        self.model = model_override or settings.llm_model
        if settings.offline_only and not is_local_or_internal_url(self.base_url):
            raise OfflineComplianceError(
                f"Blocked non-local LLM endpoint: {self.base_url}"
            )
        self._client: AsyncOpenAI | None = None
        if self.backend != "mock":
            base_url = self.base_url.rstrip("/")
            if not base_url.endswith("/v1"):
                base_url += "/v1"
            self._client = AsyncOpenAI(
                base_url=base_url,
                api_key=settings.llm_api_key or "offline-local-key",
                timeout=settings.llm_timeout_sec,
                max_retries=1,
            )

    @classmethod
    def for_deep_stage(cls, settings: Settings) -> "LocalLLMClient | None":
        """Create optional dedicated Stage-2 Deep Escalator client (e.g., LFM3-1.7B-Q8_0)."""
        if not settings.deep_llm_model:
            return None
        return cls(
            settings,
            backend_override=settings.deep_llm_backend or settings.llm_backend,
            base_url_override=settings.deep_llm_base_url or settings.llm_base_url,
            model_override=settings.deep_llm_model,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        enable_thinking: bool | None = None,
        request_logprobs: bool = False,
        guided_choice: list[str] | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()

        if self.backend == "mock":
            return self._mock_chat(messages, request_logprobs=request_logprobs, t0=t0)

        assert self._client is not None
        temp = self.settings.llm_temperature if temperature is None else temperature
        think = self.settings.llm_enable_thinking if enable_thinking is None else enable_thinking

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temp,
        }

        extra_body: dict[str, Any] = {}
        if self.backend == "ollama":
            # Avoid Qwen3 / DeepSeek runaway reasoning tokens in Fast Pass
            extra_body["think"] = bool(think)
        elif self.backend == "vllm":
            if guided_choice:
                extra_body["guided_choice"] = guided_choice
            if not think:
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            if top_k is not None:
                extra_body["top_k"] = top_k
            if repeat_penalty is not None:
                extra_body["repetition_penalty"] = repeat_penalty
        elif self.backend == "openai_compat":
            # llama.cpp server supports GBNF `grammar`, `top_k`, `repeat_penalty`, `chat_template_kwargs`
            if not think:
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            if guided_choice:
                alts = " | ".join(f'"{c}"' for c in guided_choice)
                extra_body["grammar"] = f"root ::= ({alts})"
            if top_k is not None:
                extra_body["top_k"] = top_k
            if repeat_penalty is not None:
                extra_body["repeat_penalty"] = repeat_penalty

        if request_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 10

        if extra_body:
            kwargs["extra_body"] = extra_body

        try:
            completion = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Graceful fallback if backend rejects logprobs or extra_body fields
            if request_logprobs or extra_body:
                logger.debug("Retrying LLM call without optional logprobs/extra_body (%s)", exc)
                kwargs.pop("logprobs", None)
                kwargs.pop("top_logprobs", None)
                kwargs.pop("extra_body", None)
                completion = await self._client.chat.completions.create(**kwargs)
            else:
                raise

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        choice = completion.choices[0]
        raw_content = choice.message.content or ""
        # Some OpenAI-compat servers return reasoning in `reasoning_content` / `reasoning`
        extra_reasoning = getattr(choice.message, "reasoning_content", None) or getattr(
            choice.message, "reasoning", None
        ) or ""
        visible, inline_think = strip_thinking_tags(raw_content)
        reasoning = "\n".join(p for p in [extra_reasoning, inline_think] if p).strip()

        choice_probs, has_logprobs = self._extract_choice_logprobs(choice)
        usage = getattr(completion, "usage", None)

        return LLMResponse(
            text=visible or raw_content.strip(),
            reasoning=reasoning,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            choice_probs=choice_probs,
            has_logprobs=has_logprobs,
        )

    @staticmethod
    def _extract_choice_logprobs(choice: Any) -> tuple[dict[ChoiceLetter, float], bool]:
        """Parse A/B/C/D normalized probabilities from first choice-bearing token logprobs."""
        lp_obj = getattr(choice, "logprobs", None)
        if not lp_obj:
            return {}, False
        content_lps = getattr(lp_obj, "content", None) or []
        for token_info in content_lps[:4]:
            top_lps = getattr(token_info, "top_logprobs", None) or []
            raw_logps: dict[ChoiceLetter, float] = {}
            for cand in top_lps:
                tok = (getattr(cand, "token", "") or "").strip().upper()
                if tok in CHOICES:
                    letter: ChoiceLetter = tok  # type: ignore[assignment]
                    lp_val = float(getattr(cand, "logprob", -20.0))
                    if letter not in raw_logps or lp_val > raw_logps[letter]:
                        raw_logps[letter] = lp_val
            if raw_logps:
                # Softmax over A/B/C/D (assign small floor to unseen options)
                floor_lp = min(raw_logps.values()) - 8.0
                full_lps = {c: raw_logps.get(c, floor_lp) for c in CHOICES}
                max_lp = max(full_lps.values())
                exps = {c: math.exp(v - max_lp) for c, v in full_lps.items()}
                total = sum(exps.values()) or 1.0
                probs: dict[ChoiceLetter, float] = {
                    c: round(exps[c] / total, 4) for c in CHOICES
                }
                return probs, True
        return {}, False

    @staticmethod
    def _mock_chat(
        messages: list[dict[str, Any]], *, request_logprobs: bool, t0: float
    ) -> LLMResponse:
        """Deterministic evidence-overlap solver for offline unit tests (0 network, 0 GPU)."""
        raw_content = messages[-1]["content"] if messages else ""
        if isinstance(raw_content, list):
            user_msg = "\n".join(p.get("text", "") for p in raw_content if isinstance(p, dict) and p.get("type") == "text")
        else:
            user_msg = str(raw_content)
        # Split context and options from prompt
        ctx_part = user_msg.split("CÂU HỎI:")[0].lower() if "CÂU HỎI:" in user_msg else user_msg.lower()
        opt_scores: dict[ChoiceLetter, float] = {}
        for letter in CHOICES:
            m = re.search(rf"^{letter}\.\s*(.+)$", user_msg, re.MULTILINE)
            if not m:
                opt_scores[letter] = 0.0
                continue
            opt_text = m.group(1).lower()
            words = [w for w in re.findall(r"[a-zA-Z0-9À-ỹ/_.-]{2,}", opt_text) if len(w) >= 2]
            if not words:
                opt_scores[letter] = 0.0
                continue
            hits = sum(2.0 if re.search(r"\d|0x|[-/]", w) else 1.0 for w in words if w in ctx_part)
            opt_scores[letter] = hits / (len(words) + 1.0)

        max_s = max(opt_scores.values()) if opt_scores else 0.0
        exps = {c: math.exp(3.0 * (opt_scores[c] - max_s)) for c in CHOICES}
        tot = sum(exps.values()) or 1.0
        probs: dict[ChoiceLetter, float] = {c: round(exps[c] / tot, 4) for c in CHOICES}
        best: ChoiceLetter = max(CHOICES, key=lambda c: probs[c])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if request_logprobs:
            return LLMResponse(
                text=best,
                latency_ms=round(elapsed_ms, 2),
                choice_probs=probs,
                has_logprobs=True,
            )
        return LLMResponse(
            text=f"Đối chiếu tài liệu truy xuất thấy phương án {best} khớp trực tiếp nhất.\nĐÁP ÁN: {best}",
            latency_ms=round(elapsed_ms, 2),
            choice_probs=probs,
            has_logprobs=False,
        )


async def solve_diagram_with_d1(
    d1_base_url: str,
    mcq: MCQQuestion,
    context_text: str = "",
    *,
    offline_only: bool = True,
    timeout_sec: float = 60.0,
    client: httpx.AsyncClient | None = None,
) -> tuple[ChoiceLetter, dict[ChoiceLetter, float], float, float]:
    """Multimodal schematic MCQ solver using LiquidAI `d1-2B` `/v1/systemone` `choice` primitive.

    Measured on Tesla T4 (12 Vietnamese industrial schematic PNGs): 91.7% (11/12) in p50=222 ms,
    0 output tokens (90x faster and +16.7% higher accuracy than LFM3-VL-2B).
    Returns `(predicted_choice, choice_probs, confidence_margin, latency_ms)`.
    """
    if offline_only and not is_local_or_internal_url(d1_base_url):
        raise OfflineComplianceError(f"Blocked non-local d1 multimodal endpoint: {d1_base_url}")

    url = d1_base_url.rstrip("/")
    if not url.endswith("/v1/systemone"):
        url = f"{url}/v1/systemone"

    images: list[str] = []
    for raw_path in mcq.image_paths:
        p = Path(raw_path)
        if not p.is_file():
            continue
        mime = mimetypes.guess_type(str(p))[0] or "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        images.append(f"data:{mime};base64,{b64}")

    state_parts = []
    if context_text.strip():
        state_parts.append(f"Tài liệu kỹ thuật tham khảo:\n{context_text[:2800]}")
    state_parts.append(f"Câu hỏi kỹ thuật công nghiệp dựa trên sơ đồ đính kèm:\n{mcq.question}")

    payload: dict[str, Any] = {
        "state": "\n\n".join(state_parts),
        "images": images,
        "questions": {
            "ans": {
                "type": "choice",
                "instructions": (
                    "Inspect the attached technical diagram and context carefully, then select "
                    "the single most accurate option (A, B, C, or D)."
                ),
                "criteria": {c: mcq.options.get(c, "") for c in CHOICES},
            }
        },
    }

    t0 = time.perf_counter()
    if client is not None:
        resp = await client.post(url, json=payload)
    else:
        async with httpx.AsyncClient(timeout=timeout_sec) as owned_client:
            resp = await owned_client.post(url, json=payload)
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ans_obj = resp.json()["answers"]["ans"]
    raw_choice = str(ans_obj.get("choice", "A")).strip().upper()
    pred: ChoiceLetter = raw_choice if raw_choice in CHOICES else "A"  # type: ignore[assignment]
    raw_probs = ans_obj.get("probabilities") or {}
    probs: dict[ChoiceLetter, float] = {
        c: round(float(raw_probs.get(c, 0.0)), 4) for c in CHOICES
    }
    sorted_p = sorted(probs.values(), reverse=True)
    margin = round(sorted_p[0] - sorted_p[1], 4) if len(sorted_p) >= 2 else float(ans_obj.get("confidence", 0.0))
    return pred, probs, margin, round(elapsed_ms, 2)
