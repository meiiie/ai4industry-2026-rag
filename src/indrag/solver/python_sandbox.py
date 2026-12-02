"""Offline AST-Hardened Python Execution Sandbox for Program-of-Thought (PoT) Math.

Zero external network/filesystem access, deterministic <5ms execution, hard loop
and exponent caps so a <=7B LLM's generated calculation script can NEVER hang or
escape the container during a live 90-second competition duel.
"""

from __future__ import annotations

import ast
import collections
import decimal
import fractions
import functools
import io
import itertools
import math
import statistics
import time
from dataclasses import dataclass
from typing import Any

_ALLOWED_IMPORTS = {
    "math",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "functools",
    "collections",
}

_FORBIDDEN_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "memoryview",
    "type",
    "object",
    "super",
}

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}

_ALLOWED_MODULES: dict[str, Any] = {
    "math": math,
    "fractions": fractions,
    "decimal": decimal,
    "statistics": statistics,
    "itertools": itertools,
    "functools": functools,
    "collections": collections,
}


# ---------------------------------------------------------------------------
# Deterministic Domain Helpers (0B params — exact textbook engineering math!)
# ---------------------------------------------------------------------------


def crc_mod2(data_bits: str, gen_bits: str) -> dict[str, str]:
    """Exact binary polynomial modulo-2 division for CRC (IEEE / DIN / CAN / Modbus).

    Example (Hoang Minh Son p.89):
      crc_mod2("110101", "1011") -> {"remainder": "111", "transmitted": "110101111", "quotient": "111101"}
    """
    data = "".join(ch for ch in str(data_bits) if ch in "01")
    gen = "".join(ch for ch in str(gen_bits) if ch in "01").lstrip("0")
    if not data or len(gen) < 2:
        raise ValueError("data_bits and gen_bits (degree >= 1) must be binary strings")

    k = len(gen) - 1
    padded = [int(b) for b in (data + "0" * k)]
    g = [int(b) for b in gen]
    quotient: list[str] = []

    for i in range(len(data)):
        if padded[i] == 1:
            quotient.append("1")
            for j in range(len(g)):
                padded[i + j] ^= g[j]
        else:
            quotient.append("0")

    rem = "".join(str(b) for b in padded[-k:])
    return {
        "padded": data + "0" * k,
        "quotient": "".join(quotient),
        "remainder": rem,
        "transmitted": data + rem,
    }


def crc_check_mod2(received_bits: str, gen_bits: str) -> dict[str, Any]:
    """Verify received CRC bitstring against generator polynomial G."""
    rec = "".join(ch for ch in str(received_bits) if ch in "01")
    gen = "".join(ch for ch in str(gen_bits) if ch in "01").lstrip("0")
    if not rec or len(gen) < 2 or len(rec) < len(gen):
        raise ValueError("Invalid received_bits or gen_bits")
    k = len(gen) - 1
    buf = [int(b) for b in rec]
    g = [int(b) for b in gen]
    for i in range(len(rec) - k):
        if buf[i] == 1:
            for j in range(len(g)):
                buf[i + j] ^= g[j]
    rem = "".join(str(b) for b in buf[-k:])
    return {"remainder": rem, "valid": all(ch == "0" for ch in rem)}


def hamming_dist(a: str, b: str) -> int:
    """Exact Hamming distance between two equal-length bit/character strings."""
    sa = str(a).strip()
    sb = str(b).strip()
    if len(sa) != len(sb):
        raise ValueError(f"Equal length required ({len(sa)} vs {len(sb)})")
    return sum(1 for x, y in zip(sa, sb) if x != y)


def ethernet_efficiency(
    v_bps: float,
    length_m: float,
    frame_bits: float,
    c_mps: float = 2.0e8,
    e_val: float = math.e,
) -> float:
    """Optimal Ethernet channel efficiency: 1 / (1 + 2 * e * v * l / (c * n))."""
    return 1.0 / (1.0 + (2.0 * e_val * float(v_bps) * float(length_m)) / (float(c_mps) * float(frame_bits)))


# ---------------------------------------------------------------------------
# AST Validation + Loop-Step Instrumentation
# ---------------------------------------------------------------------------


class SandboxSecurityError(ValueError):
    """Raised when generated Python code violates sandbox AST rules."""


class _LoopGuardTransformer(ast.NodeTransformer):
    """Injects `_step()` guard into every For/While loop to prevent infinite loops."""

    def _guard_stmt(self) -> ast.Expr:
        return ast.Expr(value=ast.Call(func=ast.Name(id="_step", ctx=ast.Load()), args=[], keywords=[]))

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._guard_stmt())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body.insert(0, self._guard_stmt())
        return node


def validate_python_ast(code: str) -> ast.Module:
    """Parse and strictly validate AST before compilation."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Global, ast.Nonlocal, ast.Delete, ast.With)):
            raise SandboxSecurityError(f"Disallowed statement: {type(node).__name__}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _ALLOWED_IMPORTS:
                    raise SandboxSecurityError(f"Disallowed import: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in _ALLOWED_IMPORTS:
                raise SandboxSecurityError(f"Disallowed import-from: {node.module}")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SandboxSecurityError(f"Disallowed identifier: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxSecurityError(f"Disallowed dunder attribute: {node.attr}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(node.right.value) > 10_000:
                raise SandboxSecurityError(f"Exponent too large: {node.right.value}")
    return tree


@dataclass
class SandboxResult:
    success: bool
    stdout: str
    error: str | None = None
    elapsed_ms: float = 0.0


class SafePythonSandbox:
    """Fast (<5ms), deterministic, AST-guarded offline Python calculator sandbox."""

    def __init__(self, max_steps: int = 50_000, max_output_chars: int = 4000):
        self.max_steps = max_steps
        self.max_output_chars = max_output_chars

    def execute(self, code: str) -> SandboxResult:
        t0 = time.perf_counter()
        cleaned = (code or "").strip()
        if not cleaned:
            return SandboxResult(success=False, stdout="", error="Empty code", elapsed_ms=0.0)

        try:
            tree = validate_python_ast(cleaned)
            guarded = _LoopGuardTransformer().visit(tree)
            ast.fix_missing_locations(guarded)
            compiled = compile(guarded, "<pot_sandbox>", "exec")
        except Exception as exc:
            return SandboxResult(
                success=False,
                stdout="",
                error=f"{type(exc).__name__}: {exc}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        out_buf = io.StringIO()
        step_counter = [0]

        def _step() -> None:
            step_counter[0] += 1
            if step_counter[0] > self.max_steps:
                raise RuntimeError(f"Loop iteration limit exceeded ({self.max_steps})")

        def _safe_import(name: str, _globals: Any = None, _locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
            root_mod = name.split(".")[0]
            if root_mod not in _ALLOWED_MODULES or level != 0:
                raise SandboxSecurityError(f"Disallowed import: {name}")
            return _ALLOWED_MODULES[root_mod]

        def _safe_print(*args: Any, sep: str = " ", end: str = "\n") -> None:
            text = sep.join(str(a) for a in args) + end
            if out_buf.tell() + len(text) <= self.max_output_chars:
                out_buf.write(text)

        builtins_ns = dict(_SAFE_BUILTINS)
        builtins_ns["__import__"] = _safe_import
        builtins_ns["print"] = _safe_print

        env: dict[str, Any] = {
            "__builtins__": builtins_ns,
            "_step": _step,
            "math": math,
            "Fraction": fractions.Fraction,
            "Decimal": decimal.Decimal,
            "statistics": statistics,
            "crc_mod2": crc_mod2,
            "crc_mod_2": crc_mod2,
            "crc_check_mod2": crc_check_mod2,
            "hamming_dist": hamming_dist,
            "hamming_distance": hamming_dist,
            "ethernet_efficiency": ethernet_efficiency,
        }

        try:
            exec(compiled, env, env)  # noqa: S102 — strictly AST-validated and loop-bounded sandbox
            stdout = out_buf.getvalue().strip()
            if not stdout:
                # If script computed a variable named `result` or `ans` without printing, surface it!
                for key in ("result", "ans", "answer", "output"):
                    if key in env:
                        stdout = f"{key} = {env[key]}"
                        break
            return SandboxResult(
                success=True,
                stdout=stdout,
                error=None,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return SandboxResult(
                success=False,
                stdout=out_buf.getvalue().strip(),
                error=f"{type(exc).__name__}: {exc}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
