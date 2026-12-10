"""真实的 LLM 工具调用循环（OpenAI 兼容接口 → DeepSeek API）。"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from .config import (
    BASE_URL, LLM_RETRIES, MAX_TOKENS, MAX_TURNS, MODEL, REQUEST_TIMEOUT, TEMPERATURE,
    THINKING_CONFIG, redact,
)
from .mcp_bridge import McpBridge, ToolCallRecord, openai_tool_schema


@dataclass
class AgentRun:
    """一次 Agent 会话的完整结果。"""

    final_text: str = ""
    messages: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    token_usage: dict = field(default_factory=dict)
    turns: int = 0
    execution_time_s: float = 0.0
    errors: list[str] = field(default_factory=list)
    finish_reasons: list[str] = field(default_factory=list)
    model_version: str = ""
    # 成本统计：每次 LLM 请求的实际 usage 与工具描述规模
    requests: list[dict] = field(default_factory=list)
    tools_schema_chars: int = 0
    # 预算：终止原因与生效的 token 预算（供实验记录使用）
    stop_reason: str = ""
    token_budget: int | None = None


class LlmAgent:
    """带 MCP 工具的对话循环；每一轮都真实调用 LLM 与 MCP。"""

    def __init__(self, api_key: str, model: str = MODEL, temperature: float = TEMPERATURE) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=BASE_URL, timeout=REQUEST_TIMEOUT)
        self.model = model
        self.temperature = temperature
        self._usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    async def run(
        self,
        bridge: McpBridge,
        messages: list[dict],
        *,
        enable_tools: bool = True,
        max_turns: int = MAX_TURNS,
        auditor: Any = None,
        token_budget: int | None = None,
    ) -> AgentRun:
        started = time.perf_counter()
        run = AgentRun(messages=[dict(m) for m in messages])
        if token_budget is None:
            raw_budget = os.environ.get("RSL_EXPERIMENT_TOKEN_BUDGET", "").strip()
            try:
                token_budget = int(raw_budget) if raw_budget else None
            except ValueError:
                token_budget = None
        run.token_budget = token_budget
        tools = openai_tool_schema(bridge.tools) if enable_tools else None
        run.tools_schema_chars = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
        run_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        for turn in range(max_turns):
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": run.messages,
                "temperature": self.temperature,
                "max_tokens": MAX_TOKENS,
                "extra_body": {"thinking": THINKING_CONFIG},
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            try:
                response = None
                last_exc: Exception | None = None
                for attempt in range(LLM_RETRIES):
                    try:
                        response = await self.client.chat.completions.create(**kwargs)
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        if attempt < LLM_RETRIES - 1:
                            await asyncio.sleep(2 ** attempt)
                if response is None:
                    raise last_exc or RuntimeError("LLM 调用失败")
            except Exception as exc:  # noqa: BLE001
                run.errors.append(f"llm_call_failed: {type(exc).__name__}: {redact(str(exc))[:300]}")
                run.stop_reason = "llm_error"
                break

            if response.usage:
                usage = response.usage
                run_usage["prompt_tokens"] += usage.prompt_tokens
                run_usage["completion_tokens"] += usage.completion_tokens
                run_usage["total_tokens"] += usage.total_tokens
                self._usage["prompt_tokens"] += usage.prompt_tokens
                self._usage["completion_tokens"] += usage.completion_tokens
                self._usage["total_tokens"] += usage.total_tokens
                run.requests.append({
                    "turn": turn + 1,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "message_count": len(run.messages),
                    "message_chars": len(json.dumps(run.messages, ensure_ascii=False)),
                    "finish_reason": response.choices[0].finish_reason or "",
                })

            choice = response.choices[0]
            run.model_version = response.model or run.model_version
            run.finish_reasons.append(choice.finish_reason or "")
            message = choice.message
            assistant_entry: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
            if message.tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                    for call in message.tool_calls
                ]
            run.messages.append(assistant_entry)

            if not message.tool_calls:
                run.final_text = message.content or ""
                run.turns = turn + 1
                run.stop_reason = "final"
                break

            for call in message.tool_calls:
                name = call.function.name
                raw_arguments = call.function.arguments or "{}"
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    arguments = {}
                started_call = time.perf_counter()
                try:
                    result = await bridge.call(name, arguments)
                    is_error = isinstance(result, dict) and result.get("status") == "error"
                    error_text = ""
                except Exception as exc:  # noqa: BLE001
                    result = None
                    is_error = True
                    error_text = f"{type(exc).__name__}: {redact(str(exc))[:300]}"
                    run.errors.append(f"tool_call_failed: {name}: {error_text}")
                duration = time.perf_counter() - started_call
                context_id = None
                run_id = None
                if isinstance(result, dict):
                    context_id = result.get("context_id")
                    run_id = result.get("run_id")
                    if run_id is None and isinstance(result.get("result"), dict):
                        run_id = result["result"].get("run_id")
                call_record = {
                    "tool_call_id": call.id,
                    "turn": turn + 1,
                    "name": name,
                    "tool_name": name,
                    "arguments": arguments,
                    "result": result,
                    "tool_result": result,
                    "is_error": is_error,
                    "error": error_text,
                    "duration_s": round(duration, 4),
                    "context_id": context_id,
                    "run_id": run_id,
                    "origin": "llm_mcp",
                }
                run.tool_calls.append(call_record)
                if auditor is not None and hasattr(auditor, "record_from_result"):
                    auditor.record_from_result(
                        tool_call_id=call.id, turn=turn + 1, tool_name=name,
                        arguments=arguments, result=result, is_error=is_error,
                        duration_s=duration, origin="llm_mcp", error=error_text)
                run.messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False)[:12000] if result is not None else error_text,
                })
            run.turns = turn + 1
            # 预算约束：超过 token 预算立即停止，避免无界消耗（D-02/D-03 整改）。
            if token_budget and run_usage["total_tokens"] >= token_budget:
                run.stop_reason = "token_budget_reached"
                run.errors.append(
                    f"token_budget_reached: {run_usage['total_tokens']} >= {token_budget}")
                break
            if turn == max_turns - 1:
                run.stop_reason = "max_turns_reached"
                run.errors.append("max_turns_reached")

        run.token_usage = run_usage
        run.execution_time_s = round(time.perf_counter() - started, 3)
        return run
