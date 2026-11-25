"""Compact, Zero-Persona Industrial MCQ Prompts for <=7B Local LLMs.

Avoids Wiii's 500-1500 token persona/soul prompt tax so <=7B models spend their
attention budget exclusively on technical evidence and option elimination.
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from indrag.schemas import MCQQuestion

FAST_SYSTEM_PROMPT = (
    "Bạn là kỹ sư chẩn đoán hệ thống mạng, máy tính, PLC/SCADA và an toàn công nghiệp. "
    "Ưu tiên dùng TÀI LIỆU THAM KHẢO nếu nội dung trực tiếp liên quan đến câu hỏi; "
    "nếu tài liệu không đề cập hoặc không liên quan, hãy dựa vào kiến thức kỹ thuật chuẩn xác của bạn "
    "để chọn đúng 1 đáp án (A, B, C hoặc D). "
    "CHỈ trả về ĐÚNG 1 CHỮ CÁI duy nhất (A, B, C hoặc D), không giải thích."
)

DEEP_SYSTEM_PROMPT = (
    "Bạn là kỹ sư chẩn đoán kỹ thuật công nghiệp (mạng máy tính, phần cứng/phần mềm, PLC/SCADA, ATTT công nghiệp). "
    "Ưu tiên đối chiếu TÀI LIỆU THAM KHẢO nếu trực tiếp liên quan (bỏ qua đoạn không liên quan), "
    "phân tích triệu chứng/log/thông số và loại trừ ngắn gọn các phương án sai (tối đa 4-5 dòng ngắn), "
    "rồi kết thúc bằng dòng cuối cùng ĐÚNG định dạng:\n"
    "ĐÁP ÁN: X\n"
    "(trong đó X là một trong A, B, C, D)."
)


def format_options_block(mcq: MCQQuestion) -> str:
    return "\n".join(f"{k}. {mcq.options[k].strip()}" for k in ("A", "B", "C", "D"))


def _encode_image_data_url(path_str: str) -> str | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    mime, _ = mimetypes.guess_type(str(p))
    mime = mime or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_user_content(text: str, image_paths: list[str]) -> str | list[dict[str, Any]]:
    encoded = [u for p in image_paths if (u := _encode_image_data_url(p))]
    if not encoded:
        return text
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for data_url in encoded:
        parts.append({"type": "image_url", "image_url": {"url": data_url}})
    return parts


def build_fast_messages(mcq: MCQQuestion, context: str) -> list[dict[str, Any]]:
    ctx_block = context.strip() if context.strip() else "(Không tìm thấy tài liệu liên quan trực tiếp)"
    user_text = (
        f"TÀI LIỆU THAM KHẢO:\n{ctx_block}\n\n"
        f"CÂU HỎI:\n{mcq.question.strip()}\n\n"
        f"CÁC PHƯƠNG ÁN:\n{format_options_block(mcq)}\n\n"
        "Đáp án đúng (chỉ 1 ký tự A, B, C hoặc D):"
    )
    return [
        {"role": "system", "content": FAST_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_content(user_text, mcq.image_paths)},
    ]


def build_deep_messages(mcq: MCQQuestion, context: str) -> list[dict[str, Any]]:
    ctx_block = context.strip() if context.strip() else "(Không tìm thấy tài liệu liên quan trực tiếp)"
    user_text = (
        f"TÀI LIỆU THAM KHẢO:\n{ctx_block}\n\n"
        f"CÂU HỎI:\n{mcq.question.strip()}\n\n"
        f"CÁC PHƯƠNG ÁN:\n{format_options_block(mcq)}\n\n"
        "Phân tích ngắn gọn theo từng triệu chứng/mã lỗi đối chiếu tài liệu, rồi chốt dòng cuối `ĐÁP ÁN: X`:"
    )
    return [
        {"role": "system", "content": DEEP_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_content(user_text, mcq.image_paths)},
    ]
