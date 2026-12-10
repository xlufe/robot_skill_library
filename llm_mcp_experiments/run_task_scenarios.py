"""运行任务级 LLM-MCP 编排场景并保存完整任务记录。

用法（真实 LLM API）：
    set DEEPSEEK_API_KEY=...
    python -m llm_mcp_experiments.run_task_scenarios --scenario all

输出：``llm_mcp_experiments/_runs/task_agent/<scenario>_<timestamp>.json``
记录包含 task_id、技能检索/Metadata、执行步骤、run_id、Trace 证据、失败原因、
恢复次数、最终状态与 provenance。密钥只在内存中使用，不写入记录。
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from .config import EXPERIMENT_ROOT, load_api_key, redact
from .mcp_bridge import McpBridge
from .task_agent import TaskAgent, validate_record_provenance
from .task_policy import SkillPolicy
from .task_scenarios import SCENARIOS, Scenario, get_scenario
from .verifier import evaluate_oracle
from .v13.provenance import validate_record

DEFAULT_OUTPUT = EXPERIMENT_ROOT / "_runs" / "task_agent"

# v1.3：仅对与 v1.3 Oracle 任务数据一致的旧场景启用独立验收；
# 其余旧场景没有独立 Oracle，最终状态必须标为 inconclusive，不能采用 LLM 声明。
SCENARIO_ORACLE = {
    "spatial": "E06",
}


def _evidence(record, run) -> dict:
    return {
        "record": record.to_dict(),
        "tool_calls": list(run.tool_calls),
        "agent_declared_status": record.agent_declared_status,
        "final_text": record.final_text,
        "latency_s": run.execution_time_s,
        "token_usage": dict(run.token_usage),
    }


def _apply_oracle(record, oracle) -> None:
    record.agent_declared_status = record.agent_declared_status or record.final_status
    record.oracle_status = oracle.oracle_status
    record.oracle_checks = [item.to_dict() for item in oracle.oracle_checks]
    record.oracle_failure_reason = oracle.oracle_failure_reason
    record.task_outcome = oracle.task_outcome
    record.final_status = oracle.final_status


def bridge_args(scenario: Scenario) -> list[str]:
    args = ["-m", "robot_skill_mcp"]
    if scenario.mode == "mock":
        args += ["--mode", "mock"]
    return args


async def run_scenario(scenario: Scenario, api_key: str, *, max_turns: int = 25) -> dict:
    policy = SkillPolicy(
        mode=scenario.mode,
        allow_mock_actions=scenario.allow_mock_actions,
        allow_gripper_primitives=scenario.allow_gripper_primitives,
        allow_workflows=scenario.allow_workflows,
        max_recovery_attempts=scenario.max_recovery_attempts,
    )
    async with McpBridge(bridge_args(scenario)) as bridge:
        agent = TaskAgent(
            api_key, task_id=scenario.name,
            task_description=scenario.description, policy=policy,
            max_turns=max_turns,
        )
        record, run, guarded = await agent.run(bridge)
    problems = validate_record_provenance(record)
    oracle_experiment = SCENARIO_ORACLE.get(scenario.name)
    if oracle_experiment:
        oracle = evaluate_oracle(oracle_experiment, _evidence(record, run))
        _apply_oracle(record, oracle)
    else:
        # 没有独立 Oracle 的旧场景：LLM 声明不能作为最终成功依据。
        record.agent_declared_status = (record.agent_declared_status
                                        or record.final_status)
        record.oracle_status = "not_evaluated"
        record.oracle_failure_reason = "no independent oracle for this legacy scenario"
        record.final_status = "inconclusive"
    record.provenance_problems = validate_record(record)
    return {
        "scenario": scenario.name,
        "expectation": scenario.expectation,
        "policy": {
            "mode": policy.mode,
            "allowed_skill_count": len(policy.allowed_skill_ids),
            "allow_mock_actions": policy.allow_mock_actions,
            "allow_workflows": policy.allow_workflows,
            "max_recovery_attempts": policy.max_recovery_attempts,
            "recovery_attempts": guarded.recovery_attempts,
        },
        "mcp": bridge.server_info,
        "record": record.to_dict(),
        "oracle_experiment": oracle_experiment,
        "tool_calls": list(run.tool_calls),
        "turns": run.turns,
        "tool_call_count": len(run.tool_calls),
        "provenance_problems": problems,
    }


async def _run_all(names: list[str], api_key: str, output: Path,
                   max_turns: int) -> list[dict]:
    results = []
    for name in names:
        scenario = get_scenario(name)
        print(f"[scenario] {name} mode={scenario.mode}")
        payload = await run_scenario(scenario, api_key, max_turns=max_turns)
        output.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = output / f"{name}_{stamp}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        record = payload["record"]
        print(
            f"  status={record['final_status']} skills={record['selected_skills']} "
            f"executions={len(record['execution_steps'])} "
            f"recovery={record['recovery_attempts']} denials={len(record['denials'])} "
            f"saved={path.name}")
        if payload["provenance_problems"]:
            print(f"  provenance problems: {payload['provenance_problems']}")
        results.append(payload)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run task-level LLM-MCP scenarios")
    parser.add_argument("--scenario", default="all",
                        help=f"all 或 {', '.join(sorted(SCENARIOS))}")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-turns", type=int, default=25)
    args = parser.parse_args(argv)
    names = sorted(SCENARIOS) if args.scenario == "all" else [args.scenario]
    try:
        api_key = load_api_key()
    except RuntimeError as exc:
        print(f"[error] {redact(str(exc))}")
        return 2
    asyncio.run(_run_all(names, api_key, args.output, args.max_turns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
