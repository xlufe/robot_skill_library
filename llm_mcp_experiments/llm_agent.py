"""真实的 LLM 工具调用循环（OpenAI 兼容接口 → DeepSeek API）。"""
from __future__ import annotations

import asyncio
import json
import math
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


TOKEN_ESTIMATION_MODE = "estimated_preflight"
MIN_COMPLETION_TOKENS = 128
MIN_SAFETY_MARGIN_TOKENS = 256


def _token_profile(model: str = MODEL, base_url: str = BASE_URL) -> dict[str, Any]:
    """Return a conservative provider/model profile without assuming a shared tokenizer."""
    identity = f"{model or ''} {base_url or ''}".lower()
    if "deepseek" in identity:
        provider, chars_per_token = "deepseek", 2.8
    elif "qwen" in identity or "dashscope" in identity:
        provider, chars_per_token = "qwen", 2.5
    elif "openai" in identity or "gpt-" in identity or identity.startswith("o"):
        provider, chars_per_token = "openai", 3.8
    else:
        provider, chars_per_token = "unknown", 2.5
    return {
        "provider": provider,
        "model": model,
        "estimation_mode": TOKEN_ESTIMATION_MODE,
        "reliable_tokenizer": False,
        "chars_per_token": chars_per_token,
    }


def _json_tokens(value: Any, chars_per_token: float) -> int:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return int(math.ceil(len(text) / chars_per_token)) if text else 0


def estimate_prompt_tokens(messages: list[dict], tools: list[dict] | None,
                           *, model: str = MODEL,
                           base_url: str = BASE_URL) -> dict[str, Any]:
    """Estimate prompt components conservatively for provider/model preflight."""
    profile = _token_profile(model, base_url)
    chars_per_token = float(profile["chars_per_token"])
    schema_tokens = _json_tokens(tools or [], chars_per_token)
    conversation_tokens = 0
    tool_result_tokens = 0
    for message in messages:
        estimate = 8 + _json_tokens(message, chars_per_token)
        if message.get("role") == "tool":
            tool_result_tokens += estimate
        else:
            conversation_tokens += estimate
    return {
        **profile,
        "estimated_prompt_tokens":
            schema_tokens + conversation_tokens + tool_result_tokens,
        "tool_schema_tokens_estimated": schema_tokens,
        "conversation_history_tokens_estimated": conversation_tokens,
        "tool_result_tokens_estimated": tool_result_tokens,
        "message_count": len(messages),
        "tool_count": len(tools or []),
    }


def build_request_token_budget(token_budget: int, actual_tokens_used: int,
                               prompt_estimate: dict[str, Any],
                               *, max_completion_tokens: int = MAX_TOKENS) -> dict[str, Any]:
    """Reserve prompt tokens and a safety margin before assigning Completion capacity."""
    budget = max(0, int(token_budget))
    actual = max(0, int(actual_tokens_used))
    prompt = max(0, int(prompt_estimate.get("estimated_prompt_tokens") or 0))
    safety = max(MIN_SAFETY_MARGIN_TOKENS, int(math.ceil(budget * 0.05)))
    available = budget - actual - prompt - safety
    can_request = available >= MIN_COMPLETION_TOKENS
    return {
        "token_budget": budget,
        "actual_tokens_used": actual,
        "estimated_prompt_tokens": prompt,
        "safety_margin_tokens": safety,
        "available_completion_tokens": max(0, available),
        "minimum_completion_tokens": MIN_COMPLETION_TOKENS,
        "request_max_tokens": min(max_completion_tokens, available) if can_request else 0,
        "can_request": can_request,
        "budget_enforcement_mode": TOKEN_ESTIMATION_MODE,
    }


def compact_tool_result_for_llm(result: Any, *, max_chars: int = 6000) -> str:
    """Compact a raw MCP result for the LLM conversation only.

    The full result remains in ``AgentRun.tool_calls`` and the audit JSONL.
    This function never mutates ``result``. It preserves skill_id/run_id/
    context_id/status/outputs/error/provenance and a few task-relevant fields.
    """
    if not isinstance(result, dict):
        text = json.dumps(result, ensure_ascii=False, default=str)
        return text if len(text) <= max_chars else text[:max_chars] + "...<truncated>"

    compact: dict[str, Any] = {}
    inner = result.get("result") if isinstance(result.get("result"), dict) else None

    if inner is not None:
        # execute_skill 原始返回：保留后续任务需要的关键字段。
        compact.update({
            "run_id": result.get("run_id"),
            "context_id": result.get("context_id"),
            "skill_id": inner.get("skill_id"),
            "status": inner.get("status"),
            "outputs": inner.get("outputs") or {},
            "error": result.get("error") or inner.get("error"),
        })
        provenance = inner.get("provenance")
        if isinstance(provenance, dict):
            compact["provenance"] = {
                key: provenance.get(key)
                for key in ("execution_source", "execution_mode",
                            "observation_source", "validation_environment")
                if key in provenance
            }
        if inner.get("error_details"):
            compact["error_details"] = inner["error_details"]
        verification = inner.get("verification")
        if isinstance(verification, dict):
            compact["verification"] = {
                "passed": verification.get("passed"),
                "checks": verification.get("checks"),
            }
    elif "metadata_mode" in result or ("skill_id" in result and "inputs" in result):
        # Metadata：避免在后续轮次重复传输完整公式/示例。
        for key in ("metadata_mode", "skill_id", "name", "description", "domain",
                    "level", "inputs", "outputs", "scope", "frames",
                    "preconditions", "unsupported_conditions", "success_criteria"):
            if key in result:
                compact[key] = result[key]
    elif "skills" in result:
        compact = {
            "skills": [
                {key: item.get(key) for key in ("skill_id", "name", "score", "level")
                 if isinstance(item, dict) and key in item}
                for item in result.get("skills", []) if isinstance(item, dict)
            ],
            "match_mode": result.get("match_mode"),
            "total": result.get("total"),
        }
    elif "steps" in result:
        compact = {
            "run_id": result.get("run_id"),
            "context_id": result.get("context_id"),
            "steps": [
                {key: step.get(key) for key in
                 ("index", "parent", "skill_id", "status", "run_id", "context_id",
                  "error") if isinstance(step, dict) and key in step}
                for step in result.get("steps", []) if isinstance(step, dict)
            ],
        }
    else:
        compact = {
            key: value for key, value in result.items()
            if key not in ("logs", "messages", "trace")
        }

    text = json.dumps(compact, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    # 只在超限时裁剪大数组/长字符串；原始 result 不受影响。
    compact = _shrink_for_llm(compact)
    text = json.dumps(compact, ensure_ascii=False, default=str)
    return text if len(text) <= max_chars else text[:max_chars] + "...<truncated>"


def _shrink_for_llm(value: Any, *, depth: int = 0) -> Any:
    if depth > 6:
        return "<nested>"
    if isinstance(value, str):
        return value if len(value) <= 800 else value[:800] + "...<truncated>"
    if isinstance(value, list):
        if len(value) > 20:
            return [_shrink_for_llm(item, depth=depth + 1) for item in value[:20]] + [
                {"_truncated_items": len(value) - 20}]
        return [_shrink_for_llm(item, depth=depth + 1) for item in value]
    if isinstance(value, dict):
        return {key: _shrink_for_llm(item, depth=depth + 1)
                for key, item in value.items()}
    return value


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
    budget_enforcement_mode: str = ""
    estimated_prompt_tokens: int | None = None
    safety_margin_tokens: int | None = None
    actual_total_tokens: int | None = None
    budget_overrun_tokens: int | None = None
    budget_exceeded: bool | None = None
    prompt_estimate: dict = field(default_factory=dict)
    preflight_requests: list[dict] = field(default_factory=list)
    token_estimation: dict = field(default_factory=dict)


def tool_result_is_error(result: Any) -> bool:
    """Detect top-level tool errors and nested SkillResult failures.

    ``execute_skill`` returns ``{"result": {"status": "failed"}, ...}``; checking
    only the top-level ``status`` would miss those execution failures.  The raw
    result is never modified.
    """
    if not isinstance(result, dict):
        return False
    if result.get("status") == "error":
        return True
    if result.get("is_error") is True:
        return True
    inner = result.get("result")
    if isinstance(inner, dict) and inner.get("status") == "failed":
        return True
    err = result.get("error")
    if isinstance(err, dict) and (err.get("error_code") or err.get("message")):
        return True
    return False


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
        last_prompt_estimate: dict[str, Any] = {}
        usage_observed = False

        for turn in range(max_turns):
            last_prompt_estimate = estimate_prompt_tokens(
                run.messages, tools, model=self.model, base_url=BASE_URL)
            run.prompt_estimate = dict(last_prompt_estimate)
            run.estimated_prompt_tokens = last_prompt_estimate["estimated_prompt_tokens"]
            # D-02：请求前计算剩余预算，限制本次最大生成量；不足则不再发起请求。
            if token_budget is not None:
                plan = build_request_token_budget(
                    int(token_budget), run_usage["total_tokens"],
                    last_prompt_estimate)
                run.safety_margin_tokens = plan["safety_margin_tokens"]
                run.budget_enforcement_mode = plan["budget_enforcement_mode"]
                run.preflight_requests.append({"turn": turn + 1,
                                               **last_prompt_estimate, **plan})
                if not plan["can_request"]:
                    run.stop_reason = (
                        "token_budget_reached"
                        if int(token_budget) <= 0
                        or run_usage["total_tokens"] >= int(token_budget)
                        else "token_budget_preflight_insufficient")
                    run.errors.append(
                        f"{run.stop_reason}: budget={token_budget}, "
                        f"actual={run_usage['total_tokens']}, "
                        f"estimated_prompt={plan['estimated_prompt_tokens']}, "
                        f"safety_margin={plan['safety_margin_tokens']}, "
                        f"available_completion={plan['available_completion_tokens']}")
                    break
                request_max_tokens = plan["request_max_tokens"]
            else:
                run.budget_enforcement_mode = "unbounded_observed"
                request_max_tokens = MAX_TOKENS
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": run.messages,
                "temperature": self.temperature,
                "max_tokens": request_max_tokens,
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

            if not response.usage:
                run.stop_reason = "token_usage_missing"
                run.errors.append("token_usage_missing: provider returned no usage")
                run.turns = turn + 1
                break
            usage = response.usage
            usage_observed = True
            prompt_tokens = int(usage.prompt_tokens or 0)
            completion_tokens = int(usage.completion_tokens or 0)
            actual_total = int(usage.total_tokens or prompt_tokens + completion_tokens)
            run_usage["prompt_tokens"] += prompt_tokens
            run_usage["completion_tokens"] += completion_tokens
            run_usage["total_tokens"] += actual_total
            self._usage["prompt_tokens"] += prompt_tokens
            self._usage["completion_tokens"] += completion_tokens
            self._usage["total_tokens"] += actual_total
            run.actual_total_tokens = run_usage["total_tokens"]
            if token_budget is not None:
                run.budget_overrun_tokens = max(
                    0, run_usage["total_tokens"] - int(token_budget))
                run.budget_exceeded = run.budget_overrun_tokens > 0
            run.requests.append({
                "turn": turn + 1,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": actual_total,
                "actual_total_tokens": run_usage["total_tokens"],
                "message_count": len(run.messages),
                "message_chars": len(json.dumps(run.messages, ensure_ascii=False)),
                "estimated_prompt_tokens": run.estimated_prompt_tokens,
                "tool_schema_tokens_estimated":
                    last_prompt_estimate["tool_schema_tokens_estimated"],
                "conversation_history_tokens_estimated":
                    last_prompt_estimate["conversation_history_tokens_estimated"],
                "tool_result_tokens_estimated":
                    last_prompt_estimate["tool_result_tokens_estimated"],
                "safety_margin_tokens": run.safety_margin_tokens,
                "request_max_tokens": request_max_tokens,
                "max_tokens": request_max_tokens,
                "budget_enforcement_mode": run.budget_enforcement_mode,
                "budget_overrun_tokens": run.budget_overrun_tokens,
                "budget_exceeded": run.budget_exceeded,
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

            # D-02：预算耗尽必须在任何工具调用之前终止，不能先执行再停止。
            if token_budget is not None and run_usage["total_tokens"] >= int(token_budget):
                run.final_text = message.content or ""
                run.turns = turn + 1
                run.stop_reason = ("token_budget_exceeded"
                                   if run.budget_exceeded
                                   else "token_budget_reached")
                run.errors.append(
                    f"{run.stop_reason}: {run_usage['total_tokens']} "
                    f"{'>' if run.budget_exceeded else '>='} {token_budget}")
                break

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
                    is_error = tool_result_is_error(result)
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
                    "content": (compact_tool_result_for_llm(result)
                                if result is not None else error_text),
                })
            run.turns = turn + 1
            if turn == max_turns - 1:
                run.stop_reason = "max_turns_reached"
                run.errors.append("max_turns_reached")

        if run.stop_reason == "token_usage_missing":
            run.token_usage = {
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
            }
            run.actual_total_tokens = None
            run.budget_overrun_tokens = None
            run.budget_exceeded = None
        else:
            run.token_usage = run_usage
            run.actual_total_tokens = run_usage["total_tokens"]
            if token_budget is not None and usage_observed:
                run.budget_overrun_tokens = max(
                    0, run_usage["total_tokens"] - int(token_budget))
                run.budget_exceeded = run.budget_overrun_tokens > 0
        run.token_estimation = {
            **last_prompt_estimate,
            "budget_enforcement_mode": run.budget_enforcement_mode,
            "estimated_prompt_tokens": run.estimated_prompt_tokens,
            "safety_margin_tokens": run.safety_margin_tokens,
            "actual_total_tokens": run.actual_total_tokens,
            "budget_overrun_tokens": run.budget_overrun_tokens,
            "budget_exceeded": run.budget_exceeded,
            "preflight_requests": list(run.preflight_requests),
            "limitation": (
                "No provider-native tokenizer is configured; prompt usage is a "
                "conservative provider/model heuristic, not an exact hard guarantee."
            ),
        }
        run.execution_time_s = round(time.perf_counter() - started, 3)
        return run
