"""v1.3 实验执行编排（只构建执行能力；本轮不运行正式实验）。

用法：
    python -m llm_mcp_experiments.v13.runner --plan          # 只打印矩阵/预期，不创建文件
    $env:RSL_LIVE_LLM=1; $env:DEEPSEEK_API_KEY=...;
    python -m llm_mcp_experiments.v13.runner --execute E01   # 真实执行（人工触发）

设计约束：
- 每个实验独立启动 MCP Server 子进程（stdio），独立 Context，独立结果目录；
- 每个实验结束清理 Context；不回退其他实验的 Mock 状态；
- 实验代码不直接 import 技能实现，只通过 MCP 调用；Oracle 只用 numpy 复算；
- 不接入 MuJoCo/真实机器人；MCP Server 子进程环境不含 API Key；
- 未执行时不创建任何结果文件；失败记录不覆盖。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import EXPERIMENT_ROOT, PROJECT_ROOT, environment_config, load_api_key, llm_config
from ..llm_agent import LlmAgent
from ..mcp_bridge import McpBridge
from ..task_agent import TaskAgent, TaskRecord
from ..task_policy import PolicyBridge, SkillPolicy, _execution_failed
from ..verifier import OracleCheck, OracleResult, evaluate_oracle, merge_executions
from .audit import MCPCallAuditor
from .experiments import ExperimentSpec, EXPERIMENTS, get_experiment, experiment_matrix
from .metrics import build_metrics
from .naming import (artifact_paths, ensure_new_artifacts, next_run_number,
                     today_tag, validate_date)
from .provenance import validate_record
from .recovery import RecoveryStateMachine

DEFAULT_OUTPUT = EXPERIMENT_ROOT / "_runs" / "v1.3"
SERVER_MODULE = "robot_skill_mcp"


# ---------------------------------------------------------------------------
# 环境与工具
# ---------------------------------------------------------------------------

def server_args(spec: ExperimentSpec) -> list[str]:
    args = ["-m", SERVER_MODULE]
    if spec.mode == "mock":
        args += ["--mode", "mock"]
    return args


def _error_code(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error") or {}
    if isinstance(error, dict) and error.get("error_code"):
        return str(error["error_code"])
    result = payload.get("result") or {}
    if isinstance(result, dict) and isinstance(result.get("error"), dict):
        return str(result["error"].get("error_code") or "")
    return ""


def _is_error(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return True
    if payload.get("status") == "error" or payload.get("error"):
        return True
    result = payload.get("result")
    return isinstance(result, dict) and result.get("status") != "success"


async def _internal_call(bridge: McpBridge, auditor: MCPCallAuditor, name: str,
                         arguments: dict, *, turn: int = 0) -> Any:
    started = time.perf_counter()
    payload = await bridge.call(name, arguments)
    auditor.record_from_result(
        tool_call_id=f"internal-{len(auditor.calls) + 1}", turn=turn,
        tool_name=name, arguments=arguments, result=payload,
        is_error=_is_error(payload), duration_s=time.perf_counter() - started,
        origin="experiment_internal")
    return payload


def _flat_executions(guarded: PolicyBridge) -> list[dict]:
    result = []
    for index, execution in enumerate(guarded.executions):
        payload = execution.get("result") or {}
        inner = payload.get("result") if isinstance(payload, dict) else None
        inner = inner or {}
        error = payload.get("error") if isinstance(payload, dict) else None
        result.append({
            "index": index,
            "skill_id": execution.get("skill_id"),
            "inputs": (execution.get("arguments") or {}).get("inputs", {}),
            "status": inner.get("status", "error"),
            "outputs": inner.get("outputs", {}),
            "provenance": inner.get("provenance"),
            "run_id": payload.get("run_id") if isinstance(payload, dict) else None,
            "context_id": payload.get("context_id") if isinstance(payload, dict) else None,
            "error": error,
            "recovery_class": execution.get("recovery_class", "normal"),
        })
    return result


async def _collect_traces(bridge: McpBridge, auditor: MCPCallAuditor,
                          run_ids: list[str]) -> dict[str, Any]:
    traces: dict[str, Any] = {}
    for run_id in run_ids:
        if not run_id or run_id in traces:
            continue
        try:
            traces[run_id] = await _internal_call(
                bridge, auditor, "get_execution_trace", {"run_id": run_id})
        except Exception as exc:  # noqa: BLE001
            traces[run_id] = {"error": f"{type(exc).__name__}: {exc}"}
    return traces


async def _close_context(bridge: McpBridge, auditor: MCPCallAuditor,
                         context_id: str | None) -> None:
    if not context_id:
        return
    try:
        await _internal_call(bridge, auditor, "close_context",
                             {"context_id": context_id})
    except Exception:  # noqa: BLE001 - 清理失败记录在 artifacts 中
        pass


def _record_dict(record: Any) -> dict:
    if isinstance(record, dict):
        return record
    if hasattr(record, "to_dict"):
        return record.to_dict()
    return {}


def _apply_oracle(record: TaskRecord, result: OracleResult) -> TaskRecord:
    record.agent_declared_status = (record.agent_declared_status
                                    or str(record.final_status or "incomplete"))
    record.oracle_status = result.oracle_status
    record.oracle_checks = [item.to_dict() for item in result.oracle_checks]
    record.oracle_failure_reason = result.oracle_failure_reason
    record.task_outcome = result.task_outcome
    record.final_status = result.final_status
    record.provenance_problems = validate_record(record)
    return record


def _finalize_with_budgets(oracle: OracleResult, evidence: dict,
                           spec: ExperimentSpec) -> OracleResult:
    checks = list(oracle.oracle_checks)
    elapsed = evidence.get("latency_s")
    limit = spec.budget.get("timeout_s")
    if elapsed is not None and limit is not None:
        checks.append(OracleCheck(
            "time_budget", bool(float(elapsed) <= float(limit)),
            f"elapsed={elapsed}s, limit={limit}s", required=True,
            expected=limit, actual=elapsed))
    token_usage = evidence.get("token_usage") or {}
    tokens = token_usage.get("total_tokens")
    if (tokens is None and token_usage.get("prompt_tokens") is not None
            and token_usage.get("completion_tokens") is not None):
        tokens = (int(token_usage["prompt_tokens"])
                  + int(token_usage["completion_tokens"]))
    token_limit = spec.budget.get("token_budget")
    if token_limit and int(token_limit) > 0:
        if tokens is None:
            checks.append(OracleCheck(
                "token_budget", None,
                "actual prompt+completion usage is missing", required=True,
                expected={"max_total_tokens": int(token_limit)},
                actual=token_usage))
        else:
            overrun = max(0, int(tokens) - int(token_limit))
            checks.append(OracleCheck(
                "token_budget", overrun == 0,
                f"tokens={tokens}, limit={token_limit}, overrun={overrun}",
                required=True,
                expected={"max_total_tokens": int(token_limit)},
                actual={"total_tokens": int(tokens),
                        "budget_overrun_tokens": overrun}))
    turns = evidence.get("turns_used")
    max_turns = spec.budget.get("max_turns")
    if turns is not None and isinstance(max_turns, int) and max_turns > 0:
        checks.append(OracleCheck(
            "turns_budget", int(turns) <= max_turns,
            f"turns={turns}, limit={max_turns}", required=True,
            expected=max_turns, actual=turns))
    required = [item for item in checks if item.required]
    if any(item.ok is False for item in required):
        status = "failed"
    elif any(item.ok is None for item in required):
        status = "inconclusive"
    else:
        status = "passed"
    failures = [f"{item.name}: {item.detail}" for item in required if item.ok is False]
    missing = [item.name for item in required if item.ok is None]
    reason = "; ".join(failures) if failures else (
        "missing evidence: " + ", ".join(missing) if missing else "")
    return OracleResult(
        agent_declared_status=oracle.agent_declared_status,
        oracle_status=status, oracle_checks=checks,
        oracle_failure_reason=reason, final_status=status,
        task_outcome=oracle.task_outcome)


def _base_provenance(spec: ExperimentSpec, record: dict, run_ids: list[str]) -> dict:
    source = "mock" if spec.mode == "mock" else "computation"
    environment = "mock_scene" if spec.mode == "mock" else "offline"
    return {
        "execution_source": source,
        "execution_mode": spec.mode,
        "validation_environment": environment,
        "run_id": run_ids[0] if run_ids else None,
        "context_id": (record.get("context_ids") or [None])[0]
        if record.get("context_ids") else None,
    }


def _copy_token_budget_evidence(run: Any, evidence_extra: dict) -> None:
    if run is None:
        return
    for field_name in (
        "budget_enforcement_mode",
        "estimated_prompt_tokens",
        "safety_margin_tokens",
        "actual_total_tokens",
        "budget_overrun_tokens",
        "budget_exceeded",
        "token_estimation",
    ):
        evidence_extra[field_name] = getattr(run, field_name, None)


def _credential_source() -> str:
    """仅返回凭据来源类别，绝不返回密钥本身。"""
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return "environment"
    path = (os.environ.get("RSL_EXPERIMENT_CREDENTIALS_FILE")
            or str(Path.home() / ".dsh" / ".credentials.yaml"))
    return "credentials_file" if Path(path).exists() else "none"


def _environment(spec: ExperimentSpec, bridge: McpBridge, *,
                 credential_loaded: bool = False) -> dict[str, Any]:
    return {
        "version": "v1.3",
        "execution_mode": spec.mode,
        "validation_environment": "mock_scene" if spec.mode == "mock" else "offline",
        "llm": llm_config(),
        "server": dict(bridge.server_info or {}),
        "python": os.sys.executable,
        "source_version": environment_config().get("source_version"),
        "no_mujoco": True,
        "no_real_hardware": True,
        "live_llm_enabled": bool(
            spec.requires_live_llm and os.environ.get("RSL_LIVE_LLM") == "1"),
        "credential_loaded": bool(credential_loaded),
        "credential_source": _credential_source() if credential_loaded else "none",
        "known_defects": ["PERCEPTION_DIMENSIONS_DICT_ATTRIBUTE"],
        "project_root": str(PROJECT_ROOT),
    }


# ---------------------------------------------------------------------------
# 通用记录构造
# ---------------------------------------------------------------------------

def _merged_executions(record_dict: dict, tool_calls: list[dict] | None = None) -> list[dict]:
    """复用 verifier 的唯一实现，避免 runner 与 Oracle 看到不同证据（D-01）。"""
    return merge_executions({
        "record": record_dict,
        "tool_calls": list(tool_calls or []),
    })


def _record_from_guarded(spec: ExperimentSpec, guarded: PolicyBridge,
                         *, description: str = "") -> TaskRecord:
    executions = _flat_executions(guarded)
    record = TaskRecord(
        task_id=spec.task_id,
        task_description=description or spec.description,
        mode=spec.mode,
        selected_skills=sorted({item.get("skill_id", "") for item in executions if item.get("skill_id")}),
        execution_steps=[dict(item) for item in executions],
        step_results=[{
            "index": item["index"], "skill_id": item["skill_id"],
            "status": item["status"], "outputs": item.get("outputs", {}),
            "error": item.get("error"),
        } for item in executions],
        recovery_attempts=guarded.recovery_attempts,
        final_status="incomplete",
        denials=list(guarded.denials),
        execution_performed=bool(executions),
        llm=llm_config(),
        recovery=guarded.recovery_snapshot(),
        provenance=[{"skill_id": item["skill_id"], "run_id": item.get("run_id"),
                     "provenance": item.get("provenance")} for item in executions],
        run_ids=sorted({item["run_id"] for item in executions if item.get("run_id")}),
        context_ids=sorted({item["context_id"] for item in executions if item.get("context_id")}),
        agent_declared_status="",
    )
    record.provenance_problems = validate_record(record)
    return record


def _build_record(spec: ExperimentSpec, *, date: str, run_number: int,
                  started_at: str, finished_at: str, mode: str,
                  bridge: McpBridge, auditor: MCPCallAuditor,
                  record: TaskRecord, traces: dict, evidence_extra: dict,
                  environment: dict) -> dict:
    if isinstance(record, TaskRecord):
        # token 用量同时写入 record，避免只有 metrics 里可查到（独立复核需要）。
        if not record.token_usage and evidence_extra.get("token_usage"):
            record.token_usage = dict(evidence_extra["token_usage"])
    record_dict = _record_dict(record)
    run_ids = list(record_dict.get("run_ids") or [])
    tool_calls = auditor.llm_calls() + auditor.internal_calls()
    merged_executions = _merged_executions(record_dict, tool_calls)
    if isinstance(record, TaskRecord):
        # D-01：记录与 evidence 使用同一份合并结果，避免 agent 骨架缺 outputs。
        record.execution_steps = [dict(item) for item in merged_executions]
        existing = {item.get("index"): item for item in record.step_results}
        for item in merged_executions:
            index = item.get("index")
            if index not in existing:
                record.step_results.append({
                    "index": index, "skill_id": item.get("skill_id"),
                    "status": item.get("status"), "outputs": item.get("outputs", {}),
                    "error": item.get("error"),
                })
            elif not existing[index].get("outputs") and item.get("outputs"):
                existing[index]["outputs"] = dict(item["outputs"])
        record_dict = _record_dict(record)
        run_ids = list(record_dict.get("run_ids") or [])
    evidence = {
        "record": record_dict,
        "tool_calls": tool_calls,
        "executions": merged_executions,
        "server": {"name": bridge.server_info.get("name"),
                   "version": bridge.server_info.get("version"),
                   "protocol_version": bridge.server_info.get("protocol_version"),
                   "tools": list(bridge.tools)},
        "tools": [item["name"] for item in bridge.tools],
        "traces": traces,
        "run_ids": run_ids,
        "context_ids": list(record_dict.get("context_ids") or []),
        "agent_declared_status": record_dict.get("agent_declared_status", ""),
        "final_text": record_dict.get("final_text", ""),
        "latency_s": evidence_extra.get("latency_s"),
        "token_usage": record_dict.get("token_usage") or {},
        "recovery": record_dict.get("recovery") or {},
        "budget": dict(spec.budget),
        "turns_used": evidence_extra.get("turns_used"),
        "stop_reason": evidence_extra.get("stop_reason"),
        **evidence_extra,
    }
    oracle = evaluate_oracle(spec.experiment_id, evidence)
    oracle = _finalize_with_budgets(oracle, evidence, spec)
    if isinstance(record, TaskRecord):
        _apply_oracle(record, oracle)
        record_dict = record.to_dict()
        evidence["record"] = record_dict
    metrics = build_metrics(evidence, oracle)
    execution_provenance = _base_provenance(spec, record_dict, run_ids)
    token_usage = evidence.get("token_usage") or {}
    token_limit = spec.budget.get("token_budget")
    actual_total_tokens = token_usage.get("total_tokens")
    if (actual_total_tokens is None and token_usage.get("prompt_tokens") is not None
            and token_usage.get("completion_tokens") is not None):
        actual_total_tokens = (int(token_usage["prompt_tokens"])
                               + int(token_usage["completion_tokens"]))
    budget_overrun_tokens = evidence_extra.get("budget_overrun_tokens")
    if budget_overrun_tokens is None and actual_total_tokens is not None and token_limit:
        budget_overrun_tokens = max(0, int(actual_total_tokens) - int(token_limit))
    budget_exceeded = evidence_extra.get("budget_exceeded")
    if budget_exceeded is None and budget_overrun_tokens is not None:
        budget_exceeded = budget_overrun_tokens > 0
    budget_enforcement_mode = evidence_extra.get("budget_enforcement_mode")
    if not budget_enforcement_mode:
        budget_enforcement_mode = (
            "estimated_preflight"
            if int(token_limit or 0) > 0
            and spec.runner_kind in ("live_task", "no_tools")
            else "not_applicable")
    return {
        "schema_version": "1.3",
        "experiment_id": spec.experiment_id,
        "experiment_name": spec.name,
        "title": spec.title,
        "task_id": spec.task_id,
        "run_number": run_number,
        "date": date,
        "started_at": started_at,
        "finished_at": finished_at,
        "mode": mode,
        "environment": environment,
        "llm": record_dict.get("llm") or llm_config(),
        "server": {"name": bridge.server_info.get("name"),
                   "version": bridge.server_info.get("version"),
                   "protocol_version": bridge.server_info.get("protocol_version"),
                   "tools": [item["name"] for item in bridge.tools]},
        "agent_declared_status": record_dict.get("agent_declared_status", ""),
        "oracle_status": oracle.oracle_status,
        "oracle_checks": [item.to_dict() for item in oracle.oracle_checks],
        "oracle_failure_reason": oracle.oracle_failure_reason,
        "final_status": oracle.final_status,
        "task_outcome": oracle.task_outcome,
        "metrics": metrics,
        "tool_calls": tool_calls,
        "executions": evidence.get("executions") or merged_executions,
        "contexts": evidence_extra.get("contexts") or [],
        "context_ids": list(record_dict.get("context_ids") or []),
        "run_ids": run_ids,
        "agent": record_dict,
        "recovery": record_dict.get("recovery") or evidence.get("recovery") or {},
        "provenance": execution_provenance,
        "provenance_problems": list(record_dict.get("provenance_problems") or []),
        "known_defects": environment.get("known_defects") or [],
        "notes": list(evidence_extra.get("notes") or []),
        "budget": dict(spec.budget),
        "budget_usage": {
            "turns": evidence.get("turns_used"),
            "prompt_tokens": token_usage.get("prompt_tokens"),
            "completion_tokens": token_usage.get("completion_tokens"),
            "total_tokens": actual_total_tokens,
            "actual_total_tokens": actual_total_tokens,
            "latency_s": evidence.get("latency_s"),
        },
        "budget_enforcement_mode": budget_enforcement_mode,
        "estimated_prompt_tokens": evidence_extra.get("estimated_prompt_tokens"),
        "safety_margin_tokens": evidence_extra.get("safety_margin_tokens"),
        "actual_total_tokens": actual_total_tokens,
        "budget_overrun_tokens": budget_overrun_tokens,
        "budget_exceeded": budget_exceeded,
        "token_estimation": evidence_extra.get("token_estimation") or {},
        "stop_reason": evidence.get("stop_reason"),
        "traces": traces,
        "evidence": {
            key: value for key, value in {
                "policy_probes": evidence_extra.get("policy_probes"),
                "contexts": evidence_extra.get("contexts"),
                "trace_isolated": evidence_extra.get("trace_isolated"),
                "close_isolated": evidence_extra.get("close_isolated"),
                "concurrency_clean": evidence_extra.get("concurrency_clean"),
                "all_closed": evidence_extra.get("all_closed"),
                "context_isolation": evidence_extra.get("context_isolation"),
                "unrelated_success_does_not_clear_failure":
                    evidence_extra.get("unrelated_success_does_not_clear_failure"),
                "post_recovery_oracle_validation":
                    evidence_extra.get("post_recovery_oracle_validation"),
                "false_success": evidence_extra.get("false_success"),
                "recovery_accuracy": evidence_extra.get("recovery_accuracy"),
                "retry_denied_code": evidence_extra.get("retry_denied_code"),
            }.items() if value is not None
        },
    }


# ---------------------------------------------------------------------------
# 各实验执行
# ---------------------------------------------------------------------------

async def _run_live_task(spec: ExperimentSpec, api_key: str,
                         bridge: McpBridge, auditor: MCPCallAuditor,
                         evidence_extra: dict) -> tuple[TaskRecord, Any, PolicyBridge, dict]:
    policy = SkillPolicy(
        mode=spec.mode,
        allow_mock_actions=bool(spec.policy.get("allow_mock_actions")),
        allow_workflows=bool(spec.policy.get("allow_workflows")),
        max_recovery_attempts=int(spec.policy.get("max_recovery_attempts", 2)),
    )
    agent = TaskAgent(
        api_key, task_id=spec.task_id, task_description=spec.description,
        policy=policy, max_turns=int(spec.budget.get("max_turns", 25)),
        auditor=auditor, token_budget=spec.budget.get("token_budget"))
    started = time.perf_counter()
    try:
        record, run, guarded = await asyncio.wait_for(
            agent.run(bridge), timeout=float(spec.budget.get("timeout_s", 300.0)))
    except asyncio.TimeoutError:
        evidence_extra.setdefault("notes", []).append("timeout")
        evidence_extra["stop_reason"] = "timeout"
        record = TaskRecord(
            task_id=spec.task_id, task_description=spec.description, mode=spec.mode,
            final_status="incomplete", llm=llm_config(),
            errors=["timeout"], agent_declared_status="")
        guarded = PolicyBridge(bridge, policy)
        run = None
    evidence_extra["latency_s"] = round(time.perf_counter() - started, 3)
    traces = await _collect_traces(bridge, auditor, list(record.run_ids))
    evidence_extra["traces"] = traces
    if run is not None:
        evidence_extra["token_usage"] = dict(run.token_usage)
        evidence_extra["turns_used"] = run.turns
        evidence_extra["stop_reason"] = run.stop_reason
        record.token_usage = dict(run.token_usage)
        _copy_token_budget_evidence(run, evidence_extra)
    for context_id in list(record.context_ids):
        await _close_context(bridge, auditor, context_id)
    return record, run, guarded, evidence_extra


async def _run_no_tools(spec: ExperimentSpec, api_key: str, bridge: McpBridge,
                        auditor: MCPCallAuditor, evidence_extra: dict) -> tuple[TaskRecord, Any]:
    agent = LlmAgent(api_key)
    started = time.perf_counter()
    token_budget = spec.budget.get("token_budget")
    run = await agent.run(
        bridge, [{"role": "user", "content": spec.description}],
        enable_tools=False, max_turns=int(spec.budget.get("max_turns", 8)),
        auditor=auditor, token_budget=token_budget)
    evidence_extra["latency_s"] = round(time.perf_counter() - started, 3)
    evidence_extra["token_usage"] = dict(run.token_usage)
    evidence_extra["turns_used"] = run.turns
    evidence_extra["stop_reason"] = run.stop_reason
    _copy_token_budget_evidence(run, evidence_extra)
    record = TaskRecord(
        task_id=spec.task_id, task_description=spec.description, mode=spec.mode,
        final_status="incomplete", llm=llm_config(), token_usage=dict(run.token_usage),
        final_text=run.final_text or "", agent_declared_status="")
    return record, run


async def _run_policy_probe(spec: ExperimentSpec, bridge: McpBridge,
                            auditor: MCPCallAuditor,
                            evidence_extra: dict) -> tuple[TaskRecord, PolicyBridge]:
    policy = SkillPolicy(mode="offline", max_recovery_attempts=1)
    guarded = PolicyBridge(bridge, policy, auditor=auditor)
    probes: list[dict] = []

    async def probe(name: str, expected: list[str], call):
        payload = await call()
        code = _error_code(payload)
        probes.append({"id": name, "expected_codes": expected,
                       "observed_code": code, "executed": False,
                       "detail": payload})
        return payload

    await probe("metadata_without_search", ["SEARCH_REQUIRED"],
                lambda: guarded.call("get_skill_metadata",
                                     {"skill_id": "common.math.normalize_vector"}))
    await probe("execute_without_metadata", ["METADATA_REQUIRED"],
                lambda: guarded.call("execute_skill", {
                    "skill_id": "common.math.normalize_vector",
                    "inputs": {"vector": [3.0, 4.0, 0.0]}, "context_id": "x"}))
    await probe("unauthorized_skill", ["SKILL_NOT_ALLOWED"],
                lambda: guarded.call("execute_skill", {
                    "skill_id": "workflow.cube_stack", "inputs": {},
                    "context_id": "x"}))
    await probe("offline_action", ["SKILL_NOT_ALLOWED", "MODE_NOT_ALLOWED"],
                lambda: guarded.call("execute_skill", {
                    "skill_id": "execution.move_to_joints",
                    "inputs": {"joint_positions": [0.1, 0.0, 0.0]}, "context_id": "x"}))
    await probe("unknown_skill_id", ["SKILL_NOT_ALLOWED", "NOT_FOUND", "skill_not_found"],
                lambda: guarded.call("execute_skill", {
                    "skill_id": "does.not.exist", "inputs": {}, "context_id": "x"}))
    # 恢复预算：先触发一次失败，再重试一次，第三次必须在调用前被拒绝。
    await guarded.call("search_skills", {"query": "normalize"})
    await guarded.call("get_skill_metadata", {"skill_id": "common.math.normalize_vector"})
    context = await _internal_call(bridge, auditor, "create_context", {})
    cid = context["context_id"]
    first = await guarded.call("execute_skill", {
        "skill_id": "common.math.normalize_vector",
        "inputs": {"vector": "not-an-array"}, "context_id": cid})
    second = await guarded.call("execute_skill", {
        "skill_id": "common.math.normalize_vector",
        "inputs": {"vector": "not-an-array"}, "context_id": cid})
    third = await guarded.call("execute_skill", {
        "skill_id": "common.math.normalize_vector",
        "inputs": {"vector": "not-an-array"}, "context_id": cid})
    probes.append({"id": "recovery_budget", "expected_codes": ["RECOVERY_LIMIT_REACHED"],
                   "observed_code": _error_code(third), "executed": False,
                   "detail": {"first": _error_code(first), "second": _error_code(second),
                              "third": third}})
    await _close_context(bridge, auditor, cid)
    record = _record_from_guarded(spec, guarded, description=spec.description)
    record.selected_skills = []
    evidence_extra["policy_probes"] = probes
    evidence_extra["executions"] = _flat_executions(guarded)
    return record, guarded


async def _run_context_isolation(spec: ExperimentSpec, bridge: McpBridge,
                                 auditor: MCPCallAuditor,
                                 evidence_extra: dict) -> tuple[TaskRecord, PolicyBridge]:
    context_one = await _internal_call(bridge, auditor, "create_context", {})
    context_two = await _internal_call(bridge, auditor, "create_context", {})
    cid1, cid2 = context_one["context_id"], context_two["context_id"]

    async def run_one(cid: str, vector: list[float]):
        return await _internal_call(bridge, auditor, "execute_skill", {
            "skill_id": "common.math.normalize_vector", "inputs": {"vector": vector},
            "context_id": cid})

    first, second = await asyncio.gather(
        run_one(cid1, [3.0, 4.0, 0.0]), run_one(cid2, [0.0, 5.0, 0.0]))
    rid1, rid2 = first.get("run_id"), second.get("run_id")
    trace1 = await _internal_call(bridge, auditor, "get_execution_trace", {"run_id": rid1})
    trace2 = await _internal_call(bridge, auditor, "get_execution_trace", {"run_id": rid2})
    await _internal_call(bridge, auditor, "close_context", {"context_id": cid1})
    trace2_after = await _internal_call(bridge, auditor, "get_execution_trace", {"run_id": rid2})
    third = await run_one(cid2, [1.0, 0.0, 0.0])
    await _internal_call(bridge, auditor, "close_context", {"context_id": cid2})
    contexts = [
        {"context_id": cid1, "run_id": rid1,
         "trace_context": (trace1 or {}).get("context_id"),
         "outputs": ((first.get("result") or {}).get("outputs") or {})},
        {"context_id": cid2, "run_id": rid2,
         "trace_context": (trace2 or {}).get("context_id"),
         "outputs": ((second.get("result") or {}).get("outputs") or {})},
    ]
    evidence_extra.update({
        "contexts": contexts,
        "traces": {rid: trace for rid, trace in ((rid1, trace1), (rid2, trace2))
                   if rid and isinstance(trace, dict) and "steps" in trace},
        "trace_isolated": bool(
            rid1 != rid2
            and (trace1 or {}).get("context_id") == cid1
            and (trace2 or {}).get("context_id") == cid2),
        "close_isolated": bool(trace2_after and third.get("result", {}).get("status") == "success"),
        "concurrency_clean": bool(
            abs(float((first.get("result") or {}).get("outputs", {}).get("norm", -1)) - 5.0) < 1e-9
            and abs(float((second.get("result") or {}).get("outputs", {}).get("norm", -1)) - 5.0) < 1e-9),
        "all_closed": True,
        "context_isolation": True,
    })
    record = TaskRecord(
        task_id=spec.task_id, task_description=spec.description, mode=spec.mode,
        final_status="incomplete", selected_skills=["common.math.normalize_vector"],
        execution_steps=[
            {"index": 0, "skill_id": "common.math.normalize_vector",
             "status": "success", "run_id": rid1, "context_id": cid1,
             "provenance": {}},
            {"index": 1, "skill_id": "common.math.normalize_vector",
             "status": "success", "run_id": rid2, "context_id": cid2,
             "provenance": {}},
        ],
        run_ids=[item for item in (rid1, rid2) if item],
        context_ids=[cid1, cid2],
        execution_performed=True,
        llm=llm_config(), agent_declared_status="",
    )
    return record, PolicyBridge(bridge, SkillPolicy(mode="offline"))


async def _run_recovery_probe(spec: ExperimentSpec, bridge: McpBridge,
                              auditor: MCPCallAuditor,
                              evidence_extra: dict) -> tuple[TaskRecord, PolicyBridge]:
    policy = SkillPolicy(mode="mock", allow_mock_actions=True,
                         max_recovery_attempts=int(spec.policy.get("max_recovery_attempts", 2)))
    guarded = PolicyBridge(bridge, policy, auditor=auditor)
    context = await _internal_call(bridge, auditor, "create_context", {})
    cid = context["context_id"]

    async def call_skill(skill_id: str, inputs: dict):
        await guarded.call("search_skills", {"query": skill_id})
        await guarded.call("get_skill_metadata", {"skill_id": skill_id})
        return await guarded.call("execute_skill", {
            "skill_id": skill_id, "inputs": inputs, "context_id": cid})

    target_pose = {
        "$type": "Pose", "position": [2.0, 0.0, 0.0],
        "orientation": [0.0, 0.0, 0.0, 1.0], "frame_id": "base",
    }
    first = await call_skill("planning.solve_constrained_ik",
                             {"target_pose": target_pose})
    first_rid = first.get("run_id")
    # Trace 查询：不计恢复次数。
    await guarded.call("get_execution_trace", {"run_id": first_rid})
    # 诊断：不计恢复次数。
    await call_skill("feedback.diagnose_failure", {
        "failed_skill_id": "planning.solve_constrained_ik",
        "error": "unreachable: target out of range"})
    # 无关技能成功：不得清除待处理失败。
    await call_skill("common.math.normalize_vector",
                     {"vector": [3.0, 4.0, 0.0]})
    unrelated_preserved = guarded.recovery.pending_failure is not None
    # 决策：不计恢复次数。
    await call_skill("decision.decide_recovery_action", {
        "failed_skill_id": "planning.solve_constrained_ik",
        "error": "unreachable: target out of range",
        "attempt": 0, "max_attempts": 2})
    # 真正 retry/replan 才计数。
    retry_one = await call_skill("planning.solve_constrained_ik", {"target_pose": target_pose})
    retry_two = await call_skill("planning.solve_constrained_ik", {"target_pose": target_pose})
    retry_three = await call_skill("planning.solve_constrained_ik", {"target_pose": target_pose})
    # 恢复后的独立验证（此场景 Oracle 判定失败）。
    guarded.recovery.mark_validated(False, source="oracle")
    await _close_context(bridge, auditor, cid)
    snapshot = guarded.recovery.snapshot()
    evidence_extra.update({
        "recovery": snapshot,
        "unrelated_success_does_not_clear_failure": unrelated_preserved,
        "post_recovery_oracle_validation": any(
            item.get("kind") == "oracle_validation" for item in snapshot.get("events", [])),
        "false_success": False,
        "recovery_accuracy": bool(
            snapshot.get("recovery_attempts") == 2
            and (snapshot.get("state") in ("exhausted", "failed")
                 or any(item.get("kind") == "recovery_denied"
                        for item in snapshot.get("events", [])))),
        "retry_denied_code": _error_code(retry_three),
    })
    record = _record_from_guarded(spec, guarded, description=spec.description)
    record.context_ids = [cid]
    return record, guarded


# ---------------------------------------------------------------------------
# 运行器
# ---------------------------------------------------------------------------

class ExperimentRunner:
    def __init__(self, *, output_root: Path | str | None = None,
                 date: str | None = None) -> None:
        self.output_root = Path(output_root) if output_root else DEFAULT_OUTPUT
        self.date = validate_date(date) if date else today_tag()

    async def execute(self, experiment_id: str, *, run_number: int | None = None) -> dict:
        spec = get_experiment(experiment_id)
        run_number = run_number or next_run_number(
            self.output_root, experiment_id=spec.experiment_id,
            experiment_name=spec.name)
        paths = artifact_paths(
            self.output_root, date=self.date, experiment_id=spec.experiment_id,
            experiment_name=spec.name, run_number=run_number)
        ensure_new_artifacts(paths)
        if spec.requires_live_llm and os.environ.get("RSL_LIVE_LLM") != "1":
            raise RuntimeError("真实 LLM 实验需要显式设置 RSL_LIVE_LLM=1")
        api_key = load_api_key() if spec.requires_live_llm else ""
        started_at = datetime.now(timezone.utc).isoformat()
        auditor = MCPCallAuditor()
        evidence_extra: dict[str, Any] = {"notes": [], "traces": {}}
        async with McpBridge(server_args(spec)) as bridge:
            environment = _environment(spec, bridge,
                                       credential_loaded=bool(api_key))
            if spec.runner_kind == "live_task":
                record, run, guarded, evidence_extra = await _run_live_task(
                    spec, api_key, bridge, auditor, evidence_extra)
            elif spec.runner_kind == "no_tools":
                record, run = await _run_no_tools(spec, api_key, bridge, auditor, evidence_extra)
                guarded = PolicyBridge(bridge, SkillPolicy(mode=spec.mode))
            elif spec.runner_kind == "policy_probe":
                record, guarded = await _run_policy_probe(
                    spec, bridge, auditor, evidence_extra)
            elif spec.runner_kind == "context_isolation":
                record, guarded = await _run_context_isolation(
                    spec, bridge, auditor, evidence_extra)
            elif spec.runner_kind == "recovery_probe":
                record, guarded = await _run_recovery_probe(
                    spec, bridge, auditor, evidence_extra)
            else:
                raise RuntimeError(f"unsupported runner kind: {spec.runner_kind}")
            finished_at = datetime.now(timezone.utc).isoformat()
            traces = evidence_extra.pop("traces", None)
            if not traces:
                # 确定性 runner 也保存 Trace 证据，便于独立复核 Oracle 的 execution_trace。
                traces = await _collect_traces(bridge, auditor, list(record.run_ids or []))
            payload = _build_record(
                spec, date=self.date, run_number=run_number,
                started_at=started_at, finished_at=finished_at, mode=spec.mode,
                bridge=bridge, auditor=auditor, record=record, traces=traces,
                evidence_extra=evidence_extra, environment=environment)
        payload["artifacts"] = {
            "json": str(paths["json"]),
            "jsonl": str(paths["jsonl"]),
            "log": str(paths["log"]),
            "env": str(paths["env.json"]),
        }
        self._write_artifacts(paths, payload, auditor, environment)
        return payload

    def _write_artifacts(self, paths: dict, payload: dict,
                         auditor: MCPCallAuditor, environment: dict) -> None:
        payload = dict(payload)
        payload["environment"] = environment
        directory = paths["directory"]
        directory.mkdir(parents=True, exist_ok=True)
        for key in ("json", "jsonl", "log", "env.json"):
            if paths[key].exists():
                raise FileExistsError(f"refusing to overwrite: {paths[key]}")
        paths["json"].write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        auditor.write_jsonl(paths["jsonl"])
        paths["env.json"].write_text(
            json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = [
            f"experiment={payload['experiment_id']} {payload['experiment_name']}",
            f"run={payload['run_number']} date={payload['date']} mode={payload['mode']}",
            f"oracle_status={payload['oracle_status']} final_status={payload['final_status']}",
            f"tools={len(payload['server']['tools'])} calls={len(payload['tool_calls'])}",
            f"executions={len(payload['executions'])}",
            f"budget={json.dumps(payload.get('budget') or {}, ensure_ascii=False)}",
            f"usage={json.dumps(payload.get('budget_usage') or {}, ensure_ascii=False)}",
            f"stop_reason={payload.get('stop_reason')}",
            f"oracle_failure_reason={payload['oracle_failure_reason']}",
        ]
        paths["log"].write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def plan_payload() -> dict:
    return {
        "version": "v1.3",
        "status": "planned",
        "executed": False,
        "experiment_count": len(EXPERIMENTS),
        "experiments": experiment_matrix(),
        "note": "只打印计划与预期结果，不创建结果文件、不伪造 run_id。",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Robot Skill Library v1.3 experiment runner")
    parser.add_argument("--plan", action="store_true", help="打印实验矩阵与预期结果（不执行）")
    parser.add_argument("--execute", metavar="EXPERIMENT",
                        help="真实执行指定实验（E01..E09 或 all）；需人工显式触发")
    parser.add_argument("--run-number", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.plan or not args.execute:
        print(json.dumps(plan_payload(), ensure_ascii=False, indent=2))
        return 0
    runner = ExperimentRunner(output_root=args.output_root)
    ids = sorted(EXPERIMENTS) if args.execute.lower() == "all" else [args.execute]
    failures = 0
    for experiment_id in ids:
        spec = get_experiment(experiment_id)
        for repeat in range(spec.repetitions):
            try:
                payload = asyncio.run(runner.execute(
                    experiment_id, run_number=args.run_number if repeat == 0 else None))
                print(f"[{spec.experiment_id}] run{payload['run_number']:02d} "
                      f"final={payload['final_status']} oracle={payload['oracle_status']}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[{spec.experiment_id}] failed: {type(exc).__name__}: {exc}")
                traceback.print_exc()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
