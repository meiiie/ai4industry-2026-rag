"""Live Free-Form Concise QA Solver with Program-of-Thought (PoT) Python Verification.

Built specifically for AI4Industry 2026 Live Head-to-Head Duels (90s/question):
- Accepts ANY free-form Vietnamese/English prompt (short question, pasted question + A/B/C/D,
  multi-select, True/False, or numerical calculation).
- Outputs a crisp, 1-3 line Vietnamese answer with bold key values & `[tr.X]` page citations
  so the operator can read and answer immediately.
- Automatically escalates calculation/binary/formula queries to Program-of-Thought (PoT)
  executed inside `SafePythonSandbox` (<5ms) with 1-round self-repair to eliminate LLM math bugs.
"""

from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from indrag.config import Settings
from indrag.llm.client import LocalLLMClient
from indrag.retrieval.hybrid_retriever import IndustrialHybridRetriever, RetrievalMode
from indrag.schemas import RetrievedChunk
from indrag.solver.python_sandbox import SafePythonSandbox

QueryMode = Literal["auto", "concise", "calculation"]
DetectedQuestionType = Literal["freeform", "single_choice", "multi_select", "true_false", "calculation"]

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_CALC_KEYWORD_RE = re.compile(
    r"(?:\btính\b|\bước tính\b|\bphần dư\b|\bchia nhị phân\b|\bchia đa thức\b|\bcrc\b"
    r"|\bkhoảng cách hamming\b|\bhiệu suất\b|\bsố trạm tối đa\b|\btổng dòng\b|\bdòng tiêu thụ\b"
    r"|\bthời gian truyền\b|\bchu kỳ\b|\bbit\s*stuff|\bparity\b|\bmodulo\b|\bbằng bao nhiêu\b"
    r"|\bcalculate\b|\bcompute\b|\bremainder\b|\befficiency\b|\bthroughput\b|\bbandwidth\b)",
    re.IGNORECASE,
)

_CALC_OPERAND_RE = re.compile(
    r"(?:[A-Za-z]\s*=\s*[0-9]+|[01]{5,}|\d+(?:[.,]\d+)?\s*(?:kbit/s|mbit/s|gbit/s|bps|byte|bit|mA|V|Ω|ohm|km|m|ms|µs|us|ns|MHz|kHz|W)\b|\bx\s*\^?\s*\d+)",
    re.IGNORECASE,
)

_MULTI_SELECT_RE = re.compile(
    r"(?:chọn\s+nhiều|những\s+đáp\s+án|các\s+đáp\s+án\s+đúng|các\s+phát\s+biểu\s+đúng|những\s+phát\s+biểu|chọn\s+tất\s+cả|multi-?select)",
    re.IGNORECASE,
)

_TRUE_FALSE_RE = re.compile(
    r"(?:đúng\s*(?:hay|hoặc|/)\s*sai|nhận\s+định\s+sau\s+đúng|true\s*(?:or|/)\s*false)",
    re.IGNORECASE,
)

_OPTIONS_RE = re.compile(r"(?:^|\n|\s)[A-Da-d][\.\)]\s+\S+")

LIVE_CONCISE_SYSTEM_PROMPT = (
    "Bạn là trợ lý kỹ thuật công nghiệp thi đấu trực tiếp (giới hạn 90 giây/câu). "
    "Yêu cầu TUYỆT ĐỐI:\n"
    "1. Trả lời bằng tiếng Việt SIÊU NGẮN GỌN (1-3 dòng), đi thẳng vào trọng tâm, KHÔNG mở bài, KHÔNG dài dòng.\n"
    "2. **In đậm** đáp án cuối cùng, con số, tên chuẩn, mã hàm hoặc giá trị cốt lõi.\n"
    "3. Luôn bám sát TÀI LIỆU THAM KHẢO và trích đúng số trang thực ghi sau `p.` trong tiêu đề đoạn trích (VD `[tr.152]`, KHÔNG nhầm với số thứ tự đoạn `[1]`). "
    "Nếu câu hỏi kèm lựa chọn (1 đáp án, nhiều đáp án hoặc Đúng/Sai), chốt thẳng đáp án ngay dòng đầu rồi giải thích tối đa 1 câu.\n"
    "4. Tuyệt đối không bịa số liệu trái với tài liệu."
)

POT_CODE_SYSTEM_PROMPT = (
    "Bạn là kỹ sư tính toán kỹ thuật công nghiệp. Hãy đọc TÀI LIỆU THAM KHẢO để lấy đúng công thức và hằng số, "
    "rồi BẮT ĐẦU NGAY BẰNG khối ```python ... ``` (không viết lời mở đầu hay tự tính nhẩm bằng chữ) "
    "để tính kết quả chính xác và `print(...)` ra đáp số.\n"
    "Hàm có sẵn trong sandbox (KHÔNG import, TUYỆT ĐỐI KHÔNG tự viết lại `def`): `math`, `Fraction`, "
    "`crc_mod2(data_bits, gen_bits)` (trả về dict gồm remainder, transmitted, quotient — truyền trực tiếp chuỗi gốc I và G, hàm tự thêm 0!), "
    "`crc_check_mod2(received_bits, gen_bits)`, `hamming_dist(a, b)`, "
    "`ethernet_efficiency(v_bps, length_m, frame_bits, c_mps=2e8)`.\n"
    "Ví dụ bài CRC: chỉ viết đúng 2 dòng:\n"
    "```python\n"
    "r = crc_mod2('110101', '1011')\n"
    "print(f\"R={r['remainder']}, D={r['transmitted']}\")\n"
    "```\n"
    "CHỈ xuất 1 khối ```python ... ``` hợp lệ, KHÔNG truy cập file/mạng."
)

POT_SYNTHESIS_SYSTEM_PROMPT = (
    "Bạn là trợ lý kỹ thuật công nghiệp. Dựa trên KẾT QUẢ TÍNH TOÁN ĐÃ KIỂM CHỨNG BẰNG PYTHON và TÀI LIỆU THAM KHẢO, "
    "hãy viết câu trả lời tiếng Việt SIÊU NGẮN GỌN (1-3 dòng), **in đậm** đáp số cuối cùng (và phương án đúng nếu đề có A/B/C/D), "
    "kèm số trang thực `p.XXX` trong tiêu đề đoạn trích (VD `[tr.89]`, KHÔNG dùng số thứ tự `[1]`). "
    "Tuyệt đối dùng đúng con số từ kết quả Python."
)


class LiveQARequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    mode: QueryMode = "auto"
    retrieval_mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=6, ge=1, le=12)
    use_reranker: bool | None = None


class LiveQAResponse(BaseModel):
    prompt: str
    answer: str
    detected_type: DetectedQuestionType
    mode_used: Literal["concise_rag", "python_pot_verified"]
    python_code: str | None = None
    python_output: str | None = None
    python_error: str | None = None
    python_verified: bool = False
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    query_codes: list[str] = Field(default_factory=list)
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    python_ms: float = 0.0
    total_ms: float = 0.0


def detect_question_type(prompt: str) -> DetectedQuestionType:
    text = (prompt or "").strip()
    if _CALC_KEYWORD_RE.search(text) and _CALC_OPERAND_RE.search(text):
        return "calculation"
    if _MULTI_SELECT_RE.search(text):
        return "multi_select"
    if _TRUE_FALSE_RE.search(text):
        return "true_false"
    if len(_OPTIONS_RE.findall(text)) >= 2:
        return "single_choice"
    return "freeform"


def extract_python_block(text: str) -> str | None:
    m = _CODE_BLOCK_RE.search(text or "")
    if m:
        return m.group(1).strip()
    return None


class LiveQASolver:
    """Free-form Concise Live Duel QA Solver with automatic Python PoT verification."""

    def __init__(
        self,
        settings: Settings,
        retriever: IndustrialHybridRetriever,
        llm: LocalLLMClient,
        sandbox: SafePythonSandbox | None = None,
    ):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.sandbox = sandbox or SafePythonSandbox()

    async def answer(self, req: LiveQARequest) -> LiveQAResponse:
        t0 = time.perf_counter()
        prompt = req.prompt.strip()
        detected = detect_question_type(prompt)
        use_pot = (req.mode == "calculation") or (req.mode == "auto" and detected == "calculation")

        ret_out = self.retriever.search_text(
            prompt,
            mode=req.retrieval_mode,
            top_k=req.top_k,
        )
        ctx = ret_out.context_text.strip() or "(Không tìm thấy đoạn trích trực tiếp trong tài liệu)"

        llm_ms = 0.0
        python_ms = 0.0
        python_code: str | None = None
        python_output: str | None = None
        python_error: str | None = None
        python_verified = False

        if use_pot:
            # Step 1: Program-of-Thought code generation grounded in textbook formulas/tables
            pot_msgs = [
                {"role": "system", "content": POT_CODE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"TÀI LIỆU THAM KHẢO:\n{ctx}\n\n"
                        f"BÀI TOÁN:\n{prompt}\n\n"
                        "Viết 1 khối ```python ... ``` ngắn gọn để tính và `print(...)` kết quả chính xác:"
                    ),
                },
            ]
            r_code = await self.llm.chat(
                pot_msgs,
                max_tokens=360,
                temperature=0.0,
                enable_thinking=False,
            )
            llm_ms += r_code.latency_ms
            code = extract_python_block(r_code.text)

            if code:
                python_code = code
                sb_res = self.sandbox.execute(code)
                python_ms += sb_res.elapsed_ms

                # 1-round automatic self-repair on syntax/runtime error
                if not sb_res.success:
                    repair_msgs = [
                        {"role": "system", "content": POT_CODE_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Code Python trước gặp lỗi:\n```python\n{code}\n```\n"
                                f"Lỗi: {sb_res.error}\n\n"
                                f"Bài toán gốc: {prompt}\n"
                                "Sửa lại thành 1 khối ```python ... ``` sạch và `print(...)` kết quả:"
                            ),
                        },
                    ]
                    r_fix = await self.llm.chat(
                        repair_msgs,
                        max_tokens=320,
                        temperature=0.0,
                        enable_thinking=False,
                    )
                    llm_ms += r_fix.latency_ms
                    fixed = extract_python_block(r_fix.text)
                    if fixed:
                        python_code = fixed
                        sb_res = self.sandbox.execute(fixed)
                        python_ms += sb_res.elapsed_ms

                if sb_res.success and sb_res.stdout:
                    python_output = sb_res.stdout
                    python_verified = True
                else:
                    python_error = sb_res.error or "No stdout produced"

            # Step 2: Synthesize crisp 1-3 line final answer anchored on verified Python stdout
            if python_verified and python_output:
                synth_msgs = [
                    {"role": "system", "content": POT_SYNTHESIS_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"TÀI LIỆU THAM KHẢO:\n{ctx}\n\n"
                            f"CÂU HỎI:\n{prompt}\n\n"
                            f"KẾT QUẢ PYTHON ĐÃ KIỂM CHỨNG:\n{python_output}\n\n"
                            "Chốt đáp án siêu ngắn gọn (1-3 dòng, in đậm đáp số, kèm [tr.X]):"
                        ),
                    },
                ]
                r_ans = await self.llm.chat(
                    synth_msgs,
                    max_tokens=220,
                    temperature=0.0,
                    enable_thinking=False,
                )
                llm_ms += r_ans.latency_ms
                final_answer = r_ans.text.strip() or f"**{python_output}**"
                return LiveQAResponse(
                    prompt=prompt,
                    answer=final_answer,
                    detected_type=detected,
                    mode_used="python_pot_verified",
                    python_code=python_code,
                    python_output=python_output,
                    python_error=python_error,
                    python_verified=True,
                    retrieved_chunks=ret_out.chunks,
                    query_codes=ret_out.query_codes,
                    retrieval_ms=round(ret_out.retrieval_ms, 2),
                    llm_ms=round(llm_ms, 2),
                    python_ms=round(python_ms, 2),
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # Standard Fast Concise RAG QA (free-form, single-choice, multi-select, true/false)
        type_hint = {
            "multi_select": "Lưu ý: đây là câu CHỌN NHIỀU ĐÁP ÁN. Liệt kê đầy đủ TẤT CẢ các phương án đúng ngay dòng đầu.",
            "true_false": "Lưu ý: đây là câu ĐÚNG / SAI. Chốt rõ **ĐÚNG** hay **SAI** (cho từng ý nếu có nhiều ý) ngay dòng đầu.",
            "single_choice": "Lưu ý: chốt thẳng đáp án đúng ngay dòng đầu kèm căn cứ 1 câu.",
            "calculation": "Trình bày ngắn gọn phép tính và **in đậm** đáp số cuối cùng.",
            "freeform": "Trả lời thẳng vào câu hỏi trong 1-3 dòng, **in đậm** con số / thuật ngữ cốt lõi.",
        }[detected]

        concise_msgs = [
            {"role": "system", "content": LIVE_CONCISE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{ctx}\n\n"
                    f"CÂU HỎI:\n{prompt}\n\n"
                    f"{type_hint}"
                ),
            },
        ]
        r_concise = await self.llm.chat(
            concise_msgs,
            max_tokens=240,
            temperature=0.0,
            enable_thinking=False,
        )
        llm_ms += r_concise.latency_ms
        return LiveQAResponse(
            prompt=prompt,
            answer=r_concise.text.strip(),
            detected_type=detected,
            mode_used="concise_rag",
            python_code=python_code,
            python_output=python_output,
            python_error=python_error,
            python_verified=python_verified,
            retrieved_chunks=ret_out.chunks,
            query_codes=ret_out.query_codes,
            retrieval_ms=round(ret_out.retrieval_ms, 2),
            llm_ms=round(llm_ms, 2),
            python_ms=round(python_ms, 2),
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
