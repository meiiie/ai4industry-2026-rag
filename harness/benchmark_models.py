"""Local <=7B Model Latency, Logprobs, and Calibration Smoke Benchmark."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass

from indrag.config import Settings
from indrag.llm.client import LocalLLMClient

SAMPLE_PROMPT = [
    {
        "role": "system",
        "content": "Bạn là kỹ sư chẩn đoán kỹ thuật công nghiệp. CHỈ trả về 1 chữ cái A, B, C hoặc D.",
    },
    {
        "role": "user",
        "content": (
            "TÀI LIỆU THAM KHẢO:\n"
            "[1] Modbus/TCP sử dụng cổng mặc định TCP/502. Nếu tường lửa chặn TCP/502, SCADA vẫn ping được PLC "
            "nhưng các tag hiển thị trạng thái Comm Fail / Bad Quality.\n\n"
            "CÂU HỎI:\nSCADA vẫn ping được PLC Siemens nhưng toàn bộ tag Modbus/TCP báo Comm Fail. "
            "Cổng nào cần kiểm tra đầu tiên trên tường lửa?\n"
            "A. UDP/161\nB. TCP/502\nC. TCP/22\nD. UDP/53\n"
            "Đáp án đúng:"
        ),
    },
]


@dataclass
class ModelBenchResult:
    model: str
    backend: str
    runs: int
    mean_fast_ms: float
    mean_deep_ms: float
    supports_logprobs: bool
    fast_answer: str
    choice_probs: dict
    error: str | None = None


async def benchmark_local_model(settings: Settings, runs: int = 3) -> ModelBenchResult:
    client = LocalLLMClient(settings)
    fast_times: list[float] = []
    deep_times: list[float] = []
    supports_lp = False
    last_answer = ""
    last_probs: dict = {}

    try:
        for _ in range(runs):
            r = await client.chat(
                SAMPLE_PROMPT,
                max_tokens=8,
                temperature=0.0,
                enable_thinking=False,
                request_logprobs=True,
                guided_choice=["A", "B", "C", "D"],
            )
            fast_times.append(r.latency_ms)
            supports_lp = supports_lp or r.has_logprobs
            last_answer = r.text.strip()
            last_probs = r.choice_probs

        t0 = time.perf_counter()
        _ = await client.chat(
            SAMPLE_PROMPT,
            max_tokens=160,
            temperature=0.0,
            enable_thinking=settings.llm_enable_thinking,
            request_logprobs=False,
        )
        deep_times.append((time.perf_counter() - t0) * 1000.0)

        return ModelBenchResult(
            model=settings.llm_model,
            backend=settings.llm_backend,
            runs=runs,
            mean_fast_ms=round(sum(fast_times) / len(fast_times), 2),
            mean_deep_ms=round(sum(deep_times) / len(deep_times), 2),
            supports_logprobs=supports_lp,
            fast_answer=last_answer,
            choice_probs=last_probs,
        )
    except Exception as exc:
        return ModelBenchResult(
            model=settings.llm_model,
            backend=settings.llm_backend,
            runs=runs,
            mean_fast_ms=0.0,
            mean_deep_ms=0.0,
            supports_logprobs=False,
            fast_answer="",
            choice_probs={},
            error=str(exc),
        )


def main() -> None:
    cfg = Settings()
    res = asyncio.run(benchmark_local_model(cfg))
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
