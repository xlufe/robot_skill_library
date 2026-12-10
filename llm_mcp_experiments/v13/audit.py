"""v1.3 MCP 工具调用审计：完整轨迹 + 来源分层 + 密钥脱敏。

每条记录字段（任务书要求）：

    tool_call_id / turn / tool_name / arguments / tool_result / is_error /
    duration / context_id / run_id / origin

``origin`` 区分：
- ``llm_mcp``：真实 LLM 在本轮对话中发起的 MCP 工具调用；
- ``experiment_internal``：实验编排代码直接调用 MCP（如 Context 准备、清理、
  Trace 读取），不属于 LLM 行为，不能计入 LLM 调用指标；
- ``deterministic_harness``：确定性测试/策略探针发起的调用。

任何记录在落盘前都经过递归脱敏，禁止出现 API Key。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..config import redact

_ORIGINS = frozenset({"llm_mcp", "experiment_internal", "deterministic_harness"})
_SECRET_KEY_RE = re.compile(r"(api[_-]?key|authorization|bearer|secret|password)", re.I)


def sanitize(value: Any) -> Any:
    """递归脱敏，保证 JSON 可序列化。"""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _SECRET_KEY_RE.search(key_text):
                result[key_text] = "***REDACTED***"
            else:
                result[key_text] = sanitize(item)
        return result
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact(str(value))


def contains_secret(value: Any) -> bool:
    """检测常见密钥形态（sk-... 或 key 字段名）。"""
    text = json.dumps(sanitize(value), ensure_ascii=False) if not isinstance(value, str) else value
    if re.search(r"sk-[A-Za-z0-9_\-]{8,}", text):
        return True
    raw = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
    return bool(re.search(r"sk-[A-Za-z0-9_\-]{8,}", raw))


@dataclass
class MCPCallRecord:
    tool_call_id: str
    turn: int
    tool_name: str
    arguments: dict[str, Any]
    tool_result: Any
    is_error: bool
    duration_s: float
    context_id: str | None
    run_id: str | None
    origin: str = "llm_mcp"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "turn": self.turn,
            "tool_name": self.tool_name,
            "arguments": sanitize(self.arguments),
            "tool_result": sanitize(self.tool_result),
            "is_error": bool(self.is_error),
            "duration_s": round(float(self.duration_s), 4),
            "context_id": self.context_id,
            "run_id": self.run_id,
            "origin": self.origin,
            "error": self.error,
        }


@dataclass
class MCPCallAuditor:
    """收集 MCP 工具调用轨迹；不会自动调用工具。"""

    calls: list[MCPCallRecord] = field(default_factory=list)
    run_id: str | None = None
    context_id: str | None = None

    def record(self, *, tool_call_id: str, turn: int, tool_name: str,
               arguments: dict[str, Any], tool_result: Any, is_error: bool,
               duration_s: float, context_id: str | None = None,
               run_id: str | None = None, origin: str = "llm_mcp",
               error: str = "") -> MCPCallRecord:
        if origin not in _ORIGINS:
            raise ValueError(f"unknown call origin: {origin}")
        record = MCPCallRecord(
            tool_call_id=str(tool_call_id),
            turn=int(turn),
            tool_name=str(tool_name),
            arguments=dict(arguments or {}),
            tool_result=tool_result,
            is_error=bool(is_error),
            duration_s=float(duration_s),
            context_id=context_id or self.context_id,
            run_id=run_id or self.run_id,
            origin=origin,
            error=str(error or ""),
        )
        self.calls.append(record)
        return record

    def record_from_result(self, *, tool_call_id: str, turn: int, tool_name: str,
                           arguments: dict[str, Any], result: Any, is_error: bool,
                           duration_s: float, origin: str = "llm_mcp",
                           error: str = "") -> MCPCallRecord:
        context_id = None
        run_id = None
        if isinstance(result, dict):
            context_id = result.get("context_id")
            run_id = result.get("run_id")
            if run_id is None and isinstance(result.get("result"), dict):
                run_id = result["result"].get("run_id")
        return self.record(
            tool_call_id=tool_call_id, turn=turn, tool_name=tool_name,
            arguments=arguments, tool_result=result, is_error=is_error,
            duration_s=duration_s, context_id=context_id, run_id=run_id,
            origin=origin, error=error,
        )

    # ---- 统计 ----

    def llm_calls(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.calls if item.origin == "llm_mcp"]

    def internal_calls(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.calls if item.origin != "llm_mcp"]

    def summary(self) -> dict[str, Any]:
        by_tool: dict[str, int] = {}
        by_origin: dict[str, int] = {}
        for item in self.calls:
            by_tool[item.tool_name] = by_tool.get(item.tool_name, 0) + 1
            by_origin[item.origin] = by_origin.get(item.origin, 0) + 1
        return {
            "total": len(self.calls),
            "by_tool": by_tool,
            "by_origin": by_origin,
            "errors": sum(1 for item in self.calls if item.is_error),
            "llm_mcp": by_origin.get("llm_mcp", 0),
        }

    def any_secret(self) -> bool:
        return any(contains_secret(item.to_dict()) for item in self.calls)

    # ---- 落盘 ----

    def write_jsonl(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in self.calls:
                handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
        return path

    @classmethod
    def from_agent_run(cls, run: Any, *, origin: str = "llm_mcp") -> "MCPCallAuditor":
        """从 AgentRun.tool_calls 构造审计器（兼容旧记录字段）。"""
        auditor = cls()
        for index, call in enumerate(getattr(run, "tool_calls", []) or []):
            result = call.get("result")
            is_error = bool(call.get("is_error"))
            if is_error and not call.get("error") and isinstance(result, dict):
                is_error = result.get("status") == "error"
            auditor.record_from_result(
                tool_call_id=str(call.get("tool_call_id") or f"legacy-{index + 1}"),
                turn=int(call.get("turn") or 0),
                tool_name=str(call.get("name") or ""),
                arguments=dict(call.get("arguments") or {}),
                result=result,
                is_error=is_error,
                duration_s=float(call.get("duration_s") or 0.0),
                origin=origin if call.get("origin", origin) == origin else str(call.get("origin")),
                error=str(call.get("error") or ""),
            )
        return auditor

    def extend(self, records: Iterable[dict[str, Any]]) -> None:
        for record in records:
            self.record(
                tool_call_id=str(record.get("tool_call_id", "")),
                turn=int(record.get("turn", 0)),
                tool_name=str(record.get("tool_name") or record.get("name") or ""),
                arguments=dict(record.get("arguments") or {}),
                tool_result=record.get("tool_result", record.get("result")),
                is_error=bool(record.get("is_error")),
                duration_s=float(record.get("duration_s") or record.get("duration") or 0.0),
                context_id=record.get("context_id"),
                run_id=record.get("run_id"),
                origin=str(record.get("origin", "llm_mcp")),
                error=str(record.get("error") or ""),
            )


__all__ = ["MCPCallAuditor", "MCPCallRecord", "sanitize", "contains_secret"]
