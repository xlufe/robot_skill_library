"""任务级 Robot Task Agent：LLM + MCP 的任务发现、编排、执行与失败恢复记录。

本模块复用现有 ``LlmAgent``（OpenAI 兼容接口）与 ``McpBridge``（官方 MCP
Client），不重复实现通信逻辑。安全边界由 ``SkillPolicy`` / ``PolicyBridge``
在 MCP 调用层强制执行。

任务记录包含 task_id / task_description / selected_skills / skill_metadata /
execution_plan / execution_steps / step_results / failure_reason /
recovery_attempts / final_status / provenance，并保留每个技能调用的 run_id。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .config import llm_config, redact
from .llm_agent import AgentRun, LlmAgent
from .task_policy import PolicyBridge, SkillPolicy, _execution_failed, skill_tier

SYSTEM_PROMPT = """你是 Robot Skill Library 的任务级 Agent。你只能通过 MCP 工具使用技能库，
不能编写或执行任意 Python 代码，不能直接访问机器人 SDK、RobotModel 或适配器。

必须遵循的流程：
1. 先调用 search_skills 或 list_skills 检索候选技能；未检索到的技能无法读取元数据。
2. 对候选技能调用 get_skill_metadata(mode="compact")，确认输入、输出、单位、坐标系、
   前置条件和不支持条件；信息不足时才读 mode="full"。
3. 调用 create_context 创建上下文，并在同一任务内复用；不要为每次调用新建上下文。
4. 用 execute_skill 执行技能。每次执行都必须使用 Metadata 中声明的参数名，不得编造
   技能 ID、参数或执行结果。
5. 读取返回的 result.status、result.outputs、result.provenance 和 run_id。
   result.status=success 只表示该次技能调用完成，不自动等于任务完成或物理执行成功。
6. 失败时先读取 error.error_code / error.message / error.details，再用
   get_execution_trace(run_id) 查看真实调用链；可用 decision.decide_recovery_action
   判断 retry/replan/abort，但恢复次数受策略限制，达到上限必须停止。
7. 规划成功与执行成功必须分开表述：纯计算/规划技能只证明计划可行；只有带
   provenance.execution_source=mock/simulation/hardware 的动作才算执行。
   offline 模式没有机器人后端，执行类技能会返回错误，不得声称机器人已动作。
8. 不得把 mock 结果描述为物理仿真或真实硬件验证。provenance 是执行来源的权威记录。

只允许调用当前策略白名单中的技能。若任务需要未开放的能力，明确报告 unsupported，
不要尝试绕过策略，也不要用其他技能伪装成该能力。

最后一条消息必须包含一行 JSON（不要放在工具调用里）：
{"task_status":"success|planned|failed|unsupported","summary":"...","skills_used":["..."],"recovery_attempts":0}
其中：
- success：任务目标已通过实际技能结果证明；
- planned：规划/计算已完成，但没有（也不需要）机器人执行；
- failed：执行或验证失败且未能恢复；
- unsupported：任务需要当前未开放或不支持的能力。
"""


def build_messages(task_description: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_description},
    ]


@dataclass
class TaskRecord:
    task_id: str
    task_description: str
    mode: str
    selected_skills: list[str] = field(default_factory=list)
    skill_metadata: dict[str, Any] = field(default_factory=dict)
    execution_plan: str = ""
    execution_steps: list[dict] = field(default_factory=list)
    step_results: list[dict] = field(default_factory=list)
    failure_reason: str = ""
    recovery_attempts: int = 0
    final_status: str = "incomplete"
    provenance: list[dict] = field(default_factory=list)
    run_ids: list[str] = field(default_factory=list)
    context_ids: list[str] = field(default_factory=list)
    denials: list[dict] = field(default_factory=list)
    execution_performed: bool = False
    llm: dict = field(default_factory=dict)
    token_usage: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    final_text: str = ""
    # v1.3：独立验收与恢复/来源证据
    agent_declared_status: str = ""
    oracle_status: str = "not_evaluated"
    oracle_checks: list[dict] = field(default_factory=list)
    oracle_failure_reason: str = ""
    task_outcome: str = ""
    recovery: dict = field(default_factory=dict)
    provenance_problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_description": self.task_description,
            "mode": self.mode,
            "selected_skills": list(self.selected_skills),
            "skill_metadata": self.skill_metadata,
            "execution_plan": self.execution_plan,
            "execution_steps": self.execution_steps,
            "step_results": self.step_results,
            "failure_reason": self.failure_reason,
            "recovery_attempts": self.recovery_attempts,
            "final_status": self.final_status,
            "provenance": self.provenance,
            "run_ids": self.run_ids,
            "context_ids": self.context_ids,
            "denials": self.denials,
            "execution_performed": self.execution_performed,
            "llm": self.llm,
            "token_usage": self.token_usage,
            "errors": self.errors,
            "final_text": self.final_text,
            "agent_declared_status": self.agent_declared_status,
            "oracle_status": self.oracle_status,
            "oracle_checks": self.oracle_checks,
            "oracle_failure_reason": self.oracle_failure_reason,
            "task_outcome": self.task_outcome,
            "recovery": self.recovery,
            "provenance_problems": self.provenance_problems,
        }


def _parse_declared(text: str) -> dict:
    """从最终文本中提取 Agent 声明的 JSON；解析失败返回空字典。"""
    candidates: list[str] = []
    candidates.extend(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.S))
    # 最后一个平衡的 {...}（简单括号计数，容忍尾部说明）
    start = (text or "").rfind("{")
    if start >= 0:
        depth = 0
        for index in range(start, len(text)):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:index + 1])
                    break
    for candidate in reversed(candidates):
        try:
            payload = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and payload.get("task_status"):
            return payload
    return {}


def _ordered_unique(values) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def build_task_record(task_id: str, task_description: str, *, mode: str,
                      run: AgentRun, guarded: PolicyBridge,
                      oracle_result: Any = None) -> TaskRecord:
    """把一次 LLM 会话转换为可审计的任务记录。

    ``oracle_result``（v1.3）存在时，最终状态由独立 Oracle 决定；
    Agent 声明的 ``task_status`` 只写入 ``agent_declared_status``。
    """
    metadata_by_skill: dict[str, Any] = {}
    metadata_order: list[str] = []
    for call in run.tool_calls:
        if call.get("name") != "get_skill_metadata":
            continue
        skill_id = str((call.get("arguments") or {}).get("skill_id", ""))
        result = call.get("result")
        if skill_id and isinstance(result, dict) and result.get("status") != "error":
            metadata_by_skill[skill_id] = result
            metadata_order.append(skill_id)

    steps: list[dict] = []
    step_results: list[dict] = []
    provenance: list[dict] = []
    run_ids: list[str] = []
    context_ids: list[str] = []
    failure_reason = ""
    execution_skills: list[str] = []
    for index, execution in enumerate(guarded.executions):
        payload = execution.get("result") or {}
        result = payload.get("result") if isinstance(payload, dict) else None
        result = result or {}
        skill_id = execution["skill_id"]
        execution_skills.append(skill_id)
        run_id = payload.get("run_id") if isinstance(payload, dict) else None
        context_id = payload.get("context_id") if isinstance(payload, dict) else None
        if run_id:
            run_ids.append(run_id)
        if context_id and context_id not in context_ids:
            context_ids.append(context_id)
        error = payload.get("error") if isinstance(payload, dict) else None
        step_provenance = result.get("provenance") if isinstance(result, dict) else None
        steps.append({
            "index": index,
            "skill_id": skill_id,
            "inputs": execution.get("arguments", {}).get("inputs", {}),
            "status": result.get("status", "error"),
            "run_id": run_id,
            "context_id": context_id,
            "is_retry": bool(execution.get("is_retry")),
            "recovery_class": execution.get("recovery_class", "normal"),
            "recovery_attempt": execution.get("recovery_attempt"),
            "error": error,
            "provenance": step_provenance or {},
        })
        step_results.append({
            "index": index,
            "skill_id": skill_id,
            "status": result.get("status", "error"),
            "outputs": result.get("outputs", {}),
            "error": error,
        })
        provenance.append({
            "index": index,
            "skill_id": skill_id,
            "run_id": run_id,
            "provenance": result.get("provenance"),
            "source": result.get("source"),
        })
        if error:
            failure_reason = (
                f"{skill_id}: {error.get('error_code', '')} {error.get('message', '')}".strip())

    declared = _parse_declared(run.final_text)
    last_failed = bool(guarded.executions) and _execution_failed(guarded.executions[-1].get("result"))
    any_failed = guarded.failed_executions > 0
    if guarded.recovery_limit_hit and (last_failed or not guarded.executions):
        final_status = "failed"
    elif declared.get("task_status") in {"success", "planned", "failed", "unsupported"}:
        final_status = declared["task_status"]
        # Agent 不得在最后一次调用失败后声称成功；已成功恢复的失败不阻断成功。
        if final_status == "success" and last_failed:
            final_status = "failed"
        # 没有实际技能结果时，success/planned 都缺乏证据，降级为 incomplete。
        if final_status in {"success", "planned"} and not guarded.executions:
            final_status = "incomplete"
    elif not guarded.executions and guarded.denials and all(
            item["code"] in {"SKILL_NOT_ALLOWED", "MODE_NOT_ALLOWED"}
            for item in guarded.denials):
        final_status = "unsupported"
    elif last_failed:
        final_status = "failed"
    elif guarded.executions and not any_failed:
        final_status = "success"
    elif guarded.executions:
        final_status = "failed"
    else:
        final_status = "incomplete"

    selected = _ordered_unique(
        metadata_order + [step["skill_id"] for step in steps])
    plan_text = run.final_text or ""
    for message in run.messages:
        if message.get("role") == "assistant" and (message.get("content") or "").strip():
            plan_text = message["content"].strip()
            break
    declared_status = str(declared.get("task_status") or "").strip() or final_status
    recovery_attempts = (guarded.recovery_attempts
                         if getattr(guarded, "recovery", None) is not None
                         else guarded.retry_attempts)
    recovery_snapshot = (guarded.recovery_snapshot()
                         if hasattr(guarded, "recovery_snapshot") else {})
    record = TaskRecord(
        task_id=task_id,
        task_description=task_description,
        mode=mode,
        selected_skills=selected,
        skill_metadata=metadata_by_skill,
        execution_plan=plan_text,
        execution_steps=steps,
        step_results=step_results,
        failure_reason=failure_reason,
        recovery_attempts=recovery_attempts,
        final_status=final_status,
        provenance=provenance,
        run_ids=run_ids,
        context_ids=context_ids,
        denials=list(guarded.denials),
        execution_performed=bool(guarded.executions),
        llm=llm_config(),
        token_usage=dict(run.token_usage),
        errors=[redact(item) for item in run.errors],
        final_text=redact(run.final_text or ""),
        agent_declared_status=declared_status,
        recovery=recovery_snapshot,
    )
    if oracle_result is not None:
        record.oracle_status = str(getattr(oracle_result, "oracle_status", "inconclusive"))
        record.oracle_checks = [
            item.to_dict() if hasattr(item, "to_dict") else dict(item)
            for item in getattr(oracle_result, "oracle_checks", [])
        ]
        record.oracle_failure_reason = str(
            getattr(oracle_result, "oracle_failure_reason", ""))
        record.task_outcome = str(getattr(oracle_result, "task_outcome", ""))
        # 最终状态由独立 Oracle 决定；agent 声明只作为证据保留。
        record.final_status = str(getattr(oracle_result, "final_status",
                                          record.oracle_status))
    try:
        from .v13.provenance import validate_record
        record.provenance_problems = validate_record(record)
    except Exception as exc:  # noqa: BLE001 - provenance 校验失败不能被静默忽略
        record.provenance_problems = [f"provenance validator error: {exc}"]
    return record


class TaskAgent:
    """一次任务运行：构造策略守卫、调用 LLM、生成任务记录。"""

    def __init__(self, api_key: str, *, task_id: str, task_description: str,
                 policy: SkillPolicy, max_turns: int = 25, model: str | None = None,
                 auditor: Any = None, token_budget: int | None = None):
        self.api_key = api_key
        self.task_id = task_id
        self.task_description = task_description
        self.policy = policy
        self.max_turns = max_turns
        self.model = model
        self.auditor = auditor
        self.token_budget = token_budget

    async def run(self, bridge: Any) -> tuple[TaskRecord, AgentRun, PolicyBridge]:
        guarded = PolicyBridge(bridge=bridge, policy=self.policy)
        agent = LlmAgent(self.api_key, **({"model": self.model} if self.model else {}))
        run = await agent.run(guarded, build_messages(self.task_description),
                              max_turns=self.max_turns, auditor=self.auditor,
                              token_budget=self.token_budget)
        record = build_task_record(self.task_id, self.task_description,
                                   mode=self.policy.mode, run=run, guarded=guarded)
        return record, run, guarded


def validate_record_provenance(record: TaskRecord) -> list[str]:
    """检查执行记录是否把 mock/computation 伪装成仿真或硬件。

    返回问题列表；空列表表示来源标记一致。
    """
    problems: list[str] = []
    for entry in record.provenance:
        provenance = entry.get("provenance") or {}
        source = provenance.get("execution_source")
        environment = provenance.get("validation_environment")
        if source == "hardware" and record.mode != "hardware":
            problems.append(f"{entry.get('skill_id')}: hardware without hardware context")
        if source == "simulation" and environment != "simulation":
            problems.append(f"{entry.get('skill_id')}: simulation without simulation environment")
        if source == "mock" and environment not in ("mock_scene", "task_state_simulation"):
            problems.append(f"{entry.get('skill_id')}: mock source with environment={environment}")
        if source not in (None, "computation", "mock", "simulation", "hardware"):
            problems.append(f"{entry.get('skill_id')}: unknown execution_source={source}")
    return problems


__all__ = ["TaskAgent", "TaskRecord", "build_messages", "build_task_record",
           "validate_record_provenance", "skill_tier"]
