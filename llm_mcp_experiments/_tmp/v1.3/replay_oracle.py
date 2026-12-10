"""D-01 修复的离线回归验证（只读历史记录，不写 _runs）。

对 2026-12-10 的 17 次真实运行记录重新执行 Oracle，对比修复前后的判定：
- 合并 evidence 中的 executions/execution_steps 与 record.step_results；
- 从 tool_calls 中恢复 get_execution_trace 结果作为 traces；
- 使用首轮预算（整改前）做 budget 检查，单独观察 D-01 的影响。
E04/E05/E08 的决策证据未写入首轮 JSON（整改后新增 evidence 字段），本轮跳过。
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from llm_mcp_experiments.v13.runner import _finalize_with_budgets  # noqa: E402
from llm_mcp_experiments.v13.experiments import get_experiment  # noqa: E402
from llm_mcp_experiments.verifier import evaluate_oracle  # noqa: E402

RUNS = ROOT / "llm_mcp_experiments" / "_runs" / "v1.3"
OLD_BUDGET = {
    "E01": {"max_turns": 20, "timeout_s": 300.0, "token_budget": 50000},
    "E02": {"max_turns": 25, "timeout_s": 300.0, "token_budget": 60000},
    "E03": {"max_turns": 8, "timeout_s": 300.0, "token_budget": 20000},
    "E04": {"max_turns": 0, "timeout_s": 120.0, "token_budget": 0},
    "E05": {"max_turns": 0, "timeout_s": 120.0, "token_budget": 0},
    "E06": {"max_turns": 25, "timeout_s": 300.0, "token_budget": 60000},
    "E07": {"max_turns": 30, "timeout_s": 300.0, "token_budget": 80000},
    "E08": {"max_turns": 0, "timeout_s": 180.0, "token_budget": 0},
    "E09": {"max_turns": 20, "timeout_s": 300.0, "token_budget": 40000},
}
SKIP = {"E04", "E05", "E08"}  # 首轮未保存决策证据，无法离线复算


def recover_traces(payload: dict) -> dict:
    traces = {}
    for call in payload.get("tool_calls") or []:
        if str(call.get("tool_name")) != "get_execution_trace":
            continue
        result = call.get("tool_result") or call.get("result")
        if isinstance(result, dict) and "steps" in result and result.get("run_id"):
            traces[str(result["run_id"])] = result
    return traces


def build_evidence(payload: dict) -> dict:
    record = payload.get("agent") or {}
    metrics = payload.get("metrics") or {}
    evidence = {
        "record": record,
        "executions": payload.get("executions") or [],
        "tool_calls": payload.get("tool_calls") or [],
        "server": payload.get("server") or {},
        "tools": (payload.get("server") or {}).get("tools") or [],
        "traces": recover_traces(payload),
        "run_ids": payload.get("run_ids") or [],
        "context_ids": payload.get("context_ids") or [],
        "agent_declared_status": payload.get("agent_declared_status") or "",
        "final_text": record.get("final_text") or "",
        "latency_s": metrics.get("latency_s"),
        "token_usage": metrics.get("token_usage") or record.get("token_usage") or {},
        "recovery": record.get("recovery") or payload.get("recovery") or {},
        "budget": OLD_BUDGET[payload["experiment_id"]],
        "turns_used": (payload.get("budget_usage") or {}).get("turns"),
        **(payload.get("evidence") or {}),
    }
    return evidence


def _old_spec(experiment_id: str):
    import dataclasses
    if os.environ.get("REPLAY_NEW_BUDGET") == "1":
        return get_experiment(experiment_id)
    spec = get_experiment(experiment_id)
    return dataclasses.replace(spec, budget=dict(OLD_BUDGET[experiment_id]))


def main() -> int:
    changed = 0
    checked = 0
    for path in sorted(RUNS.glob("*/*.json")):
        if ".env." in path.name:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        experiment_id = payload["experiment_id"]
        if experiment_id in SKIP:
            print(f"{experiment_id} run{payload['run_number']}: skipped (no decision evidence)")
            continue
        evidence = build_evidence(payload)
        try:
            oracle = evaluate_oracle(experiment_id, evidence)
        except Exception as exc:  # noqa: BLE001
            print(f"{experiment_id} run{payload['run_number']}: oracle error {exc}")
            continue
        finalized = _finalize_with_budgets(
            oracle,
            {"latency_s": evidence["latency_s"],
             "token_usage": evidence["token_usage"],
             "turns_used": evidence["turns_used"]},
            # 用首轮预算复算，单独观察 D-01 对判定的影响（不混入 D-02 调整）。
            _old_spec(experiment_id))
        before = payload.get("oracle_status")
        after = finalized.oracle_status
        checked += 1
        if before != after:
            changed += 1
        print(f"{experiment_id} run{payload['run_number']}: before={before} "
              f"after={after} tokens={evidence['token_usage'].get('total_tokens')}")
        if after != "passed":
            failed = [c.name for c in finalized.oracle_checks if c.ok is False]
            missing = [c.name for c in finalized.oracle_checks if c.ok is None]
            print(f"    failed={failed} missing={missing}")
    print(f"checked={checked} changed={changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
