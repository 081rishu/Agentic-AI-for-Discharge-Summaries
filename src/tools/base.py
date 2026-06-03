"""
Shared result contract for all clinical tools.
Every tool returns: {code, msg, data}

Codes:
  0  ok        — found, data is reliable
  1  not_found — searched, genuinely absent in documents
  2  partial   — found but incomplete or low-confidence
  3  conflict  — contradictory data found across sources
  4  pending   — documented as pending in source ("report awaited")
  5  flagged   — safety or reconciliation issue raised
  6  error     — tool itself failed (retry or fallback)
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    code: int
    msg: str
    data: Any = None

    @property
    def ok(self) -> bool:
        return self.code == 0


def ok(data: Any, msg: str = "ok") -> ToolResult:
    return ToolResult(code=0, msg=msg, data=data)


def not_found(msg: str) -> ToolResult:
    return ToolResult(code=1, msg=msg, data=None)


def partial(data: Any, msg: str) -> ToolResult:
    return ToolResult(code=2, msg=msg, data=data)


def conflict(data: Any, msg: str) -> ToolResult:
    return ToolResult(code=3, msg=msg, data=data)


def pending(data: Any, msg: str) -> ToolResult:
    return ToolResult(code=4, msg=msg, data=data)


def flagged(data: Any, msg: str) -> ToolResult:
    return ToolResult(code=5, msg=msg, data=data)


def error(msg: str, data: Any = None) -> ToolResult:
    return ToolResult(code=6, msg=msg, data=data)
