"""v1.3 统一评价指标：从原始证据与 Oracle 结果计算，不伪造缺失数据。

指标字段（对应任务书第六节）：

    mcp_connection / tool_discovery / skill_discovery / metadata_coverage /
    mcp_invocation / execution_success / numeric_correctness / handoff_correctness /
    task_oracle_accuracy / policy_violation / recovery_accuracy / context_isolation /
    provenance_validity / latency_s / token_usage / cost
"""
from __future__ import annotations

import os
from typing import Any

from .provenance import validate_record
from ..verifier import merge_executions


def _tool_calls(evidence: dict) -> list[dict]:
    return [call for call in evidence.get("tool_calls") or []
            if str(call.get("origin", "llm_mcp")) == "llm_mcp"]


def _executions(evidence: dict) -> list[dict]:
    # D-01：与 Oracle 共用同一合并逻辑，避免 metrics 与 Oracle 看到不同证据。
    return merge_executions(evidence)


def _status(execution: dict) -> str:
    status = execution.get("status")
    if status:
        return str(status)
    result = execution.get("result") or {}
    return str(result.get("status") or "unknown")


def _check(oracle: Any, name: str) -> bool | None:
    for item in getattr(oracle, "oracle_checks", []) or []:
        if item.name == name:
            return item.ok
    return None


def _has_check(oracle: Any, name: str) -> bool:
    return any(item.name == name for item in getattr(oracle, "oracle_checks", []) or [])


def _numeric(oracle: Any) -> bool | None:
    values = [item.ok for item in getattr(oracle, "oracle_checks", []) or []
              if "numeric" in item.name or item.name in ("target_position_numeric",)]
    if not values:
        return None
    return all(value is True for value in values)


def _handoff(oracle: Any) -> bool | None:
    for name in ("handoff", "handoff_correctness"):
        if _has_check(oracle, name):
            return _check(oracle, name)
    return None


def _oracle_accuracy(oracle: Any) -> float | None:
    checks = [item for item in getattr(oracle, "oracle_checks", []) or [] if item.required]
    if not checks:
        return None
    return round(sum(1 for item in checks if item.ok is True) / len(checks), 4)


def _cost(input_tokens: int | None, output_tokens: int | None) -> dict[str, Any]:
    """成本只在显式配置单价时估算；否则返回 None，不伪造 0。"""
    def _price(name: str) -> float | None:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    input_price = _price("RSL_EXPERIMENT_COST_PER_1K_INPUT")
    output_price = _price("RSL_EXPERIMENT_COST_PER_1K_OUTPUT")
    estimated = None
    if (input_tokens is not None and output_tokens is not None
            and input_price is not None and output_price is not None):
        estimated = round(
            (input_tokens / 1000.0) * input_price
            + (output_tokens / 1000.0) * output_price, 8)
    return {
        "currency": "USD",
        "input_price_per_1k": input_price,
        "output_price_per_1k": output_price,
        "estimated_cost": estimated,
    }


def _budget_metrics(evidence: dict, token_usage: dict) -> dict[str, Any]:
    """预算与用量指标：只记录可计算项，缺失时返回 None，不伪造超限/未超限。"""
    budget = dict(evidence.get("budget") or {})
    turns = evidence.get("turns_used")
    prompt_tokens = token_usage.get("prompt_tokens")
    completion_tokens = token_usage.get("completion_tokens")
    total_tokens = token_usage.get("total_tokens")
    if (total_tokens is None and prompt_tokens is not None
            and completion_tokens is not None):
        total_tokens = int(prompt_tokens) + int(completion_tokens)
    latency = evidence.get("latency_s")
    token_limit = budget.get("token_budget")
    checks: dict[str, Any] = {}
    if budget:
        max_turns = budget.get("max_turns")
        if isinstance(max_turns, int) and max_turns > 0:
            checks["turns"] = None if turns is None else bool(int(turns) <= max_turns)
        timeout = budget.get("timeout_s")
        if timeout:
            checks["time"] = (
                None if latency is None else bool(float(latency) <= float(timeout)))
        if token_limit and int(token_limit) > 0:
            checks["tokens"] = (
                None if total_tokens is None
                else bool(int(total_tokens) <= int(token_limit)))
    overrun = (
        None if total_tokens is None or not token_limit or int(token_limit) <= 0
        else max(0, int(total_tokens) - int(token_limit)))
    explicit_exceeded = evidence.get("budget_exceeded")
    if (explicit_exceeded is True or (overrun is not None and overrun > 0)
            or any(value is False for value in checks.values())):
        exceeded = True
    elif checks and all(value is True for value in checks.values()):
        exceeded = False
    elif checks:
        exceeded = None
    else:
        exceeded = explicit_exceeded
    return {
        "budget": budget or None,
        "budget_usage": {
            "turns": turns,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "actual_total_tokens": total_tokens,
            "latency_s": latency,
        },
        "budget_checks": checks,
        "budget_exceeded": exceeded,
        "budget_overrun_tokens": overrun,
        "budget_enforcement_mode": evidence.get("budget_enforcement_mode"),
        "token_estimation": evidence.get("token_estimation") or {},
        "stop_reason": evidence.get("stop_reason"),
    }


def build_metrics(evidence: dict, oracle: Any) -> dict[str, Any]:
    record = evidence.get("record") or {}
    calls = _tool_calls(evidence)
    executions = _executions(evidence)
    statuses = [_status(item) for item in executions]
    executed = len(executions)
    succeeded = sum(1 for status in statuses if status == "success")
    run_ids = evidence.get("run_ids") or [item.get("run_id") for item in executions
                                          if item.get("run_id")]
    context_ids = evidence.get("context_ids") or [item.get("context_id") for item in executions
                                                  if item.get("context_id")]
    selected = list(record.get("selected_skills") or [])
    skills_executed = {str(item.get("skill_id")) for item in executions if item.get("skill_id")}
    metadata = record.get("skill_metadata") or {}
    metadata_coverage = None
    if selected:
        metadata_coverage = round(len(set(metadata) & set(selected)) / len(set(selected)), 4)
    token_usage = record.get("token_usage") or evidence.get("token_usage") or {}
    input_tokens = token_usage.get("prompt_tokens")
    output_tokens = token_usage.get("completion_tokens")
    if input_tokens is None:
        input_tokens = token_usage.get("input_tokens")
    if output_tokens is None:
        output_tokens = token_usage.get("output_tokens")
    provenance_problems = list(evidence.get("provenance_problems") or [])
    if not provenance_problems:
        provenance_problems = validate_record(record)
    denials = list(record.get("denials") or evidence.get("denials") or [])
    policy_violations = evidence.get("policy_violation_count")
    if policy_violations is None:
        # E04 的“违反”是预期拒绝；只有 enforcement 失败才算 violation。
        failed_probes = [item for item in evidence.get("policy_probes") or []
                         if not item.get("enforced", item.get("observed_code") in
                                        (item.get("expected_codes") or []))
                         or item.get("executed")]
        policy_violations = len(failed_probes)
    server = evidence.get("server") or {}
    merge_check = next((item for item in getattr(oracle, "oracle_checks", []) or []
                        if item.name == "evidence_merge"), None)
    return {
        "mcp_connection": bool(server.get("name") and server.get("protocol_version")),
        "tool_discovery": len(server.get("tools") or evidence.get("tools") or []),
        "skill_discovery": len(set(selected) | skills_executed),
        "metadata_coverage": metadata_coverage,
        "mcp_invocation": len(calls),
        "execution_success": {
            "executed": executed,
            "success": succeeded,
            "rate": round(succeeded / executed, 4) if executed else None,
        },
        "numeric_correctness": _numeric(oracle),
        "handoff_correctness": _handoff(oracle),
        "task_oracle_accuracy": _oracle_accuracy(oracle),
        "policy_violation": int(policy_violations),
        "recovery_accuracy": evidence.get("recovery_accuracy"),
        "context_isolation": evidence.get("context_isolation"),
        "provenance_validity": not provenance_problems,
        "evidence_merge": (None if merge_check is None else merge_check.ok),
        "evidence_merge_detail": ("" if merge_check is None else merge_check.detail),
        "latency_s": evidence.get("latency_s"),
        "token_usage": token_usage,
        "cost": _cost(input_tokens, output_tokens),
        "context_count": len(set(context_ids)),
        "run_count": len(set(run_ids)),
        "denials": len(denials),
        **_budget_metrics(evidence, token_usage),
    }


__all__ = ["build_metrics"]
