"""基于多轮原始实验记录重新评估（只读原始记录，不覆盖任何记录目录）。

- 加载 ``REPORT_ROOT/experiments``（round1）与 ``REPORT_ROOT/experiments_round2``
  （round2 补跑）；同一 (task_id, group, run) 以较新轮次覆盖，原始文件不修改；
- 用修正后的评价逻辑重算 correctness；
- 重放生成代码：捕获**全部** MCP 工具调用（代码层由 SkillClient 在 _call_tool 层统一
  记录），核对 9 个 B 组代码生成任务的调用完整性、顺序、call_id 唯一性、参数/返回值、
  独立数值验证与 Context 生命周期；
- 输出 results/ 下的分层调用视图、调用核对、成本统计、指标汇总与源码版本记录。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import code_runner, config, tasks, verifier
from .config import REPORT_ROOT
from .run_experiments import aggregate, write_metrics_audit, write_summary

EXPERIMENTS = ["exp1_discovery", "exp2_single_skill", "exp3_composition",
               "exp4_scope", "exp5_codegen"]
DEFAULT_RECORD_DIRS = ("experiments", "experiments_round2")

# 统一调用记录要求字段（所有 MCP 工具；execute_skill 额外要求 skill_id/inputs/outputs）
CALL_REQUIRED_FIELDS = ("call_id", "tool_name", "arguments", "result", "status",
                        "execution_time_ms")
EXECUTE_REQUIRED_FIELDS = CALL_REQUIRED_FIELDS + ("skill_id", "inputs", "outputs")


def record_dirs() -> list[Path]:
    """记录目录列表：由 RSL_EXPERIMENT_RECORD_DIRS 配置（逗号分隔，默认两轮）。"""
    configured = os.environ.get("RSL_EXPERIMENT_RECORD_DIRS", "")
    names = [item.strip() for item in configured.split(",") if item.strip()] \
        if configured else list(DEFAULT_RECORD_DIRS)
    directories = []
    for name in names:
        candidate = Path(name)
        directory = candidate if candidate.is_absolute() else REPORT_ROOT / name
        if directory.is_dir():
            directories.append(directory)
    return directories


_CACHE: dict | None = None


def load_all_records(force: bool = False) -> tuple[dict[str, list[dict]], dict]:
    """加载全部轮次记录，按 (task_id, group, run) 合并（后加载的轮次覆盖）。"""
    global _CACHE
    if _CACHE is not None and not force:
        return _CACHE["by_experiment"], _CACHE["meta"]
    merged: dict[tuple, dict] = {}
    source_counts: dict[str, int] = {}
    overwritten = 0
    directories = record_dirs()
    for directory in directories:
        source = directory.name
        source_counts.setdefault(source, 0)
        for experiment_dir in sorted(directory.glob("*")):
            if not experiment_dir.is_dir():
                continue
            for path in sorted(experiment_dir.glob("*.json")):
                if path.name == "environment.json":
                    continue
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                record["record_source"] = source
                source_counts[source] += 1
                key = (record.get("task_id"), record.get("group"), record.get("run"))
                if key in merged:
                    overwritten += 1
                merged[key] = record
    by_experiment: dict[str, list[dict]] = defaultdict(list)
    for record in merged.values():
        by_experiment[record.get("experiment", "unknown")].append(record)
    meta = {
        "record_dirs": [str(directory) for directory in directories],
        "source_counts": source_counts,
        "unique_runs": len(merged),
        "overwritten_by_newer_round": overwritten,
    }
    _CACHE = {"by_experiment": dict(by_experiment), "meta": meta}
    return dict(by_experiment), meta


def load_records(experiment: str) -> list[dict]:
    """兼容入口：返回合并后的某实验记录。"""
    by_experiment, _ = load_all_records()
    return by_experiment.get(experiment, [])


def _task_map() -> dict[str, tasks.Task]:
    return {task.task_id: task for task in tasks.TASKS}


def _record_key(record: dict) -> str:
    return f"{record.get('task_id')}__group{record.get('group')}__run{record.get('run')}"


def _is_execute_call(call: dict) -> bool:
    """兼容旧记录：旧格式只有 execute_skill 且无 tool_name 字段。"""
    if call.get("tool_name"):
        return call.get("tool_name") == "execute_skill"
    return bool(call.get("skill_id"))


def _execute_calls(calls: list[dict]) -> list[dict]:
    return [call for call in calls if _is_execute_call(call)]


def replay_generated_code(records_by_experiment: dict[str, list[dict]],
                          timeout_s: float = 180.0) -> dict[str, dict]:
    """重放生成代码，获取真实 SkillClient 记录的全部 MCP 工具调用日志（不修改记录）。"""
    runtime: dict[str, dict] = {}
    for experiment in ("exp2_single_skill", "exp3_composition", "exp5_codegen"):
        for record in records_by_experiment.get(experiment, []):
            code = record.get("generated_code") or ""
            if not code:
                continue
            key = _record_key(record)
            try:
                result = code_runner.run_generated_code(
                    code, f"replay_{key.replace('/', '_')}",
                    allow_skill_client=(record.get("group") == "B"),
                    timeout_s=timeout_s,
                )
                runtime[key] = {
                    "returncode": result.get("returncode"),
                    "timeout": result.get("timeout"),
                    "tool_calls": result.get("tool_calls", []),
                    "skill_calls": result.get("skill_calls", []),
                    "stdout": (result.get("stdout") or "")[:4000],
                }
            except Exception as exc:  # noqa: BLE001
                runtime[key] = {"returncode": None, "tool_calls": [], "skill_calls": [],
                                "error": f"{type(exc).__name__}: {exc}"}
    return runtime


def _verify_call_output(call: dict) -> bool | None:
    """用独立 verifier 核对单次 MCP 调用的返回结果；无法核对返回 None。"""
    skill_id = call.get("skill_id")
    inputs = call.get("inputs") or {}
    outputs = call.get("outputs") or {}
    try:
        if skill_id == "common.math.normalize_vector":
            return verifier.check_normalize(outputs, inputs.get("vector"))["ok"]
        if skill_id == "common.math.transform_points":
            return verifier.check_transform_points(
                outputs, inputs.get("transform"), inputs.get("points"))["ok"]
        if skill_id == "common.geometry.quat_to_rotmat":
            return verifier.check_quat_to_rotmat(outputs, inputs.get("quaternion"))["ok"]
        if skill_id == "common.geometry.rotmat_to_quat":
            return verifier.check_rotmat_to_quat(outputs, inputs.get("matrix"))["ok"]
        if skill_id == "common.kinematics.forward_kinematics":
            return verifier.check_fk(outputs, inputs.get("joint_positions"), tasks.DEFAULT_LINKS)["ok"]
        if skill_id == "common.kinematics.compute_jacobian":
            return verifier.check_jacobian(outputs, inputs.get("joint_positions"), tasks.DEFAULT_LINKS)["ok"]
        if skill_id == "common.kinematics.check_joint_limits":
            return verifier.check_joint_limits(outputs, inputs.get("joint_positions"))["ok"]
    except (TypeError, ValueError, KeyError):
        return False
    return None


def _context_lifecycle(calls: list[dict]) -> dict:
    """检查一次代码运行内的 Context 生命周期（允许顺序多段、不允许未关闭/串用）。

    规则：
    - 每次 create_context 必须配对一次 close_context（同一 context_id）；
    - execute_skill 必须发生在某个已创建且未关闭的 context 内；
    - close_context 必须关闭当前仍然打开的 context；
    - 允许“create → execute* → close”重复多段（生成代码可能分多段会话）；
    - 所有调用状态必须为 success。
    """
    names = [call.get("tool_name") or ("execute_skill" if call.get("skill_id") else "")
             for call in calls]
    open_contexts: dict[str, int] = {}
    errors: list[str] = []
    create_count = 0
    close_count = 0
    execute_count = 0
    for index, (call, name) in enumerate(zip(calls, names)):
        context_id = (call.get("arguments", {}).get("context_id")
                      or call.get("context_id")
                      or (call.get("result") or {}).get("context_id"))
        if name == "create_context":
            create_count += 1
            context_id = (call.get("context_id")
                          or (call.get("result") or {}).get("context_id"))
            if not context_id:
                errors.append(f"create_without_context_id:{call.get('call_id')}")
            elif context_id in open_contexts:
                errors.append(f"duplicate_context_id:{context_id}")
            else:
                open_contexts[context_id] = index
        elif name == "execute_skill":
            execute_count += 1
            if context_id not in open_contexts:
                errors.append(f"execute_outside_open_context:{context_id}")
        elif name == "close_context":
            close_count += 1
            if context_id not in open_contexts:
                errors.append(f"close_without_open_context:{context_id}")
            else:
                del open_contexts[context_id]
    status_all_success = all(call.get("status") == "success"
                             for call in calls
                             if (call.get("tool_name") or "") in
                             {"create_context", "execute_skill", "close_context"})
    ok = bool(
        create_count >= 1
        and create_count == close_count
        and execute_count >= 1
        and not open_contexts
        and not errors
        and status_all_success
    )
    create_ids = [call.get("context_id") or (call.get("result") or {}).get("context_id")
                  for call in calls if (call.get("tool_name") or "") == "create_context"]
    close_ids = [call.get("arguments", {}).get("context_id") or call.get("context_id")
                 for call in calls if (call.get("tool_name") or "") == "close_context"]
    return {
        "ok": ok,
        "context_count": create_count,
        "create_count": create_count,
        "close_count": close_count,
        "execute_count": execute_count,
        "create_context_ids": create_ids,
        "close_context_ids": close_ids,
        "open_at_end": sorted(open_contexts),
        "errors": errors,
        "status_all_success": status_all_success,
        "tool_sequence": names,
    }


def verify_code_calls(records_by_experiment: dict[str, list[dict]],
                      runtime_calls: dict[str, dict]) -> list[dict]:
    """逐 run 核对代码层全部 MCP 调用（9 个 B 组代码生成任务重点核对）。

    六项检查：
    1. all_tool_calls_recorded：全部工具调用带完整公共字段，且原始记录的 execute_skill
       调用序列与重放一致（原始记录未丢失技能执行调用）；
    2. order_consistent：重放 execute_skill 顺序与原始记录一致；
    3. call_ids_unique：call_id 在单次运行内唯一；
    4. arguments_results_complete：参数与返回结果完整（execute_skill 含 inputs/outputs）；
    5. execute_outputs_verified：execute_skill 输出通过独立数值验证；
    6. context_lifecycle_ok：create_context → execute_skill → close_context 生命周期正确。
    """
    rows: list[dict] = []
    for experiment in ("exp2_single_skill", "exp3_composition", "exp5_codegen"):
        for record in records_by_experiment.get(experiment, []):
            code = record.get("generated_code") or ""
            if not code:
                continue
            key = _record_key(record)
            group = record.get("group")
            runtime = runtime_calls.get(key) or {}
            calls = list(runtime.get("tool_calls") or [])
            executes = _execute_calls(calls)
            recorded = record.get("code_mcp_calls") or []
            recorded_executes = _execute_calls(recorded)
            recorded_ids = [call.get("skill_id") for call in recorded_executes]
            replay_ids = [call.get("skill_id") for call in executes]
            code_layer = group == "B"

            common_fields_complete = all(
                all(field in call for field in CALL_REQUIRED_FIELDS) for call in calls)
            execute_fields_complete = all(
                all(field in call for field in EXECUTE_REQUIRED_FIELDS) for call in executes)
            call_ids = [call.get("call_id") for call in calls]
            call_ids_unique = len(set(call_ids)) == len(call_ids)
            arguments_complete = all(
                isinstance(call.get("arguments"), dict) for call in calls)
            results_complete = all(
                call.get("result") is not None for call in calls)
            execute_io_complete = all(
                isinstance(call.get("inputs"), dict) and isinstance(call.get("outputs"), dict)
                for call in executes)
            outputs_verified = [
                {"call_id": call.get("call_id"), "skill_id": call.get("skill_id"),
                 "output_verified": _verify_call_output(call)}
                for call in executes
            ]
            verified_values = [item["output_verified"] for item in outputs_verified
                               if item["output_verified"] is not None]
            lifecycle = _context_lifecycle(calls) if code_layer else {
                "ok": None, "note": "A 组无 SkillClient，不适用"}
            order_consistent = (replay_ids == recorded_ids) if code_layer else None

            rows.append({
                "record_key": key,
                "experiment": experiment,
                "group": group,
                "record_source": record.get("record_source"),
                "code_layer_applicable": code_layer,
                "generated_code_chars": len(code),
                "tool_call_count": len(calls) if code_layer else None,
                "execute_skill_count": len(executes) if code_layer else None,
                "recorded_execute_skill_count": len(recorded_executes) if code_layer else None,
                "replay_returncode": runtime.get("returncode"),
                "tool_call_breakdown": dict(Counter(
                    call.get("tool_name") or "execute_skill" for call in calls))
                if code_layer else None,
                "checks": {
                    "all_tool_calls_recorded": (
                        bool(calls) and common_fields_complete and execute_fields_complete
                        and replay_ids == recorded_ids) if code_layer else None,
                    "order_consistent": order_consistent,
                    "call_ids_unique": call_ids_unique if code_layer else None,
                    "arguments_results_complete": (
                        arguments_complete and results_complete and execute_io_complete)
                    if code_layer else None,
                    "execute_outputs_verified": (
                        all(verified_values) if verified_values else None)
                    if code_layer else None,
                    "context_lifecycle_ok": lifecycle.get("ok"),
                },
                "common_fields_complete": common_fields_complete if code_layer else None,
                "execute_fields_complete": execute_fields_complete if code_layer else None,
                "arguments_complete": arguments_complete if code_layer else None,
                "results_complete": results_complete if code_layer else None,
                "execute_io_complete": execute_io_complete if code_layer else None,
                "outputs_verified": outputs_verified if code_layer else [],
                "context_lifecycle": lifecycle,
            })
    return rows


def summarize_verification(rows: list[dict]) -> dict:
    """汇总 6 项检查的通过数/总数（仅统计 B 组代码层适用 run）。"""
    applicable = [row for row in rows if row.get("code_layer_applicable")]
    check_names = (
        "all_tool_calls_recorded",
        "order_consistent",
        "call_ids_unique",
        "arguments_results_complete",
        "execute_outputs_verified",
        "context_lifecycle_ok",
    )
    checks: dict[str, dict] = {}
    for name in check_names:
        values = [row["checks"].get(name) for row in applicable]
        passed = sum(1 for value in values if value is True)
        total = sum(1 for value in values if value is not None)
        checks[name] = {
            "passed": passed,
            "total": total,
            "value": round(passed / total, 4) if total else None,
        }
    total_tool_calls = sum(row.get("execute_skill_count") or 0 for row in applicable)
    return {
        "runs_with_generated_code": len(rows),
        "code_layer_runs": len(applicable),
        "code_layer_tool_calls": sum(row.get("tool_call_count") or 0 for row in applicable),
        "code_layer_execute_skill_calls": total_tool_calls,
        "checks": checks,
        "all_checks_passed": all(
            item["passed"] == item["total"] for item in checks.values() if item["total"]),
    }


def _flatten_records(records_by_experiment: dict[str, list[dict]]) -> list[dict]:
    return [record for records in records_by_experiment.values() for record in records]


def build_code_mcp_layer_view(records_by_experiment: dict[str, list[dict]],
                              runtime_calls: dict[str, dict],
                              record_meta: dict) -> dict:
    """构建两层 MCP 调用的分层视图（LLM 对话层 / 生成代码层，分别统计）。"""
    llm_by_tool: Counter = Counter()
    llm_by_block: dict[tuple, dict] = defaultdict(lambda: {
        "tool_calls": 0, "execute_skill_calls": 0, "by_tool": Counter()})
    code_by_tool: Counter = Counter()
    context_creates = 0
    context_closes = 0
    calls_by_run: dict[str, dict] = {}
    for record in _flatten_records(records_by_experiment):
        key = _record_key(record)
        experiment = record.get("experiment", "")
        group = record.get("group", "")
        llm_calls = list(record.get("tool_calls") or [])
        block = llm_by_block[(experiment, group)]
        for call in llm_calls:
            name = call.get("name") or ""
            llm_by_tool[name] += 1
            block["tool_calls"] += 1
            block["by_tool"][name] += 1
            if name == "execute_skill":
                block["execute_skill_calls"] += 1
        runtime = runtime_calls.get(key)
        if runtime is None or group != "B":
            continue
        code_calls = list(runtime.get("tool_calls") or [])
        calls_by_run[key] = {
            "group": group,
            "experiment": experiment,
            "record_source": record.get("record_source"),
            "replay_returncode": runtime.get("returncode"),
            "tool_calls": code_calls,
        }
        for call in code_calls:
            name = call.get("tool_name") or (
                "execute_skill" if call.get("skill_id") else "")
            if name:
                code_by_tool[name] += 1
            if name == "create_context":
                context_creates += 1
            elif name == "close_context":
                context_closes += 1
    return {
        "layers": {
            "llm_dialog": {
                "source": "experiments*/<实验>/<task>__group<A|B>__run<n>.json 的 tool_calls",
                "tool_calls_total": sum(llm_by_tool.values()),
                "execute_skill_calls": sum(
                    block["execute_skill_calls"] for block in llm_by_block.values()),
                "by_tool": dict(sorted(llm_by_tool.items())),
                "by_experiment": {
                    f"{experiment}/{group}": {
                        "tool_calls": block["tool_calls"],
                        "execute_skill_calls": block["execute_skill_calls"],
                        "by_tool": dict(sorted(block["by_tool"].items())),
                    }
                    for (experiment, group), block in sorted(llm_by_block.items())
                },
            },
            "generated_code": {
                "source": "evaluate 重放 9 个 B 组代码任务，SkillClient 在 _call_tool 层"
                          "记录的完整调用日志（results/code_runtime_calls.json）",
                "runs_with_mcp_calls": len(calls_by_run),
                "tool_calls_total": sum(code_by_tool.values()),
                "execute_skill_calls": sum(
                    len(_execute_calls(runtime.get("tool_calls") or []))
                    for runtime in runtime_calls.values()),
                "by_tool": dict(sorted(code_by_tool.items())),
                "context_creates": context_creates,
                "context_closes": context_closes,
                "note": "原始 round1/round2 记录采集时 SkillClient 只记录 execute_skill；"
                        "全部 9 个工具的完整调用追踪由本次 _call_tool 层改造 + 重放得到。",
            },
        },
        "record_sources": record_meta,
        "calls_by_run": calls_by_run,
    }


def re_evaluate(
    records_by_experiment: dict[str, list[dict]],
    runtime_calls: dict[str, dict] | None = None,
) -> dict:
    """按当前评价逻辑重算 correctness；原始记录只读，修改发生在内存副本。"""
    task_map = _task_map()
    evaluated: dict[str, list[dict]] = {}
    flat: list[dict] = []
    for experiment, records in records_by_experiment.items():
        evaluated[experiment] = []
        for record in records:
            record_copy = dict(record)
            execution = dict(record.get("code_execution_result") or {})
            key = _record_key(record)
            if runtime_calls and key in runtime_calls:
                execution["skill_calls"] = runtime_calls[key].get("skill_calls", [])
                execution["replay_returncode"] = runtime_calls[key].get("returncode")
            record_copy["code_execution_result"] = execution
            # 生成代码运行期间的 MCP 调用作为独立层注入（与 LLM 层 tool_calls 分开）
            if not record_copy.get("code_mcp_calls"):
                record_copy["code_mcp_calls"] = execution.get("skill_calls", [])
            if runtime_calls and key in runtime_calls:
                record_copy["code_tool_calls"] = runtime_calls[key].get("tool_calls", [])
                record_copy["code_call_source"] = "replay"

            task = task_map.get(record.get("task_id"))
            correctness: dict = {}
            error = ""
            if task is not None and record.get("group") == "B":
                checker = task.check
            elif task is not None and record.get("group") == "A":
                checker = task.check_a or task.check
            else:
                checker = None
            if checker is not None:
                try:
                    correctness = checker(record_copy)
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                    correctness = {"check_error": error}
            else:
                correctness = {"check_error": "no_checker_for_task"}
            record_copy["correctness"] = correctness
            evaluated[experiment].append(record_copy)
            flat.append({
                "task_id": record.get("task_id"),
                "experiment": experiment,
                "group": record.get("group"),
                "run": record.get("run"),
                "record_source": record.get("record_source"),
                "correctness": correctness,
                "check_error": error,
            })
    return {"records": evaluated, "correctness_by_run": flat}


def run(replay_code: bool = True) -> dict:
    records_by_experiment, record_meta = load_all_records(force=True)
    runtime_calls: dict[str, dict] = {}
    if replay_code:
        runtime_calls = replay_generated_code(records_by_experiment)
    reevaluated = re_evaluate(records_by_experiment, runtime_calls)
    summary = aggregate(reevaluated["records"], runtime_calls)
    summary["record_sources"] = record_meta
    summary["source_version"] = config.source_version()

    results = REPORT_ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    generated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    source_version = config.source_version()
    (results / "evaluation.json").write_text(json.dumps({
        "evaluation_version": 2,
        "generated_at": generated_at,
        "record_sources": record_meta,
        "source_records": record_meta.get("unique_runs"),
        "source_version": source_version,
        "note": ("由 llm_mcp_experiments.evaluate 基于多轮原始记录重算；"
                 "未修改 experiments/ 与 experiments_round2/ 原始数据。"),
        "correctness_by_run": reevaluated["correctness_by_run"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    (results / "source_version.json").write_text(json.dumps({
        "generated_at": generated_at,
        "note": "评估时源码版本（git commit + 源码树哈希），用于报告与源码版本对应。",
        **source_version,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    if runtime_calls:
        (results / "code_runtime_calls.json").write_text(json.dumps({
            "generated_at": generated_at,
            "note": ("重放生成代码得到的真实 SkillClient 调用日志（全部 9 个 MCP 工具，"
                     "含参数/返回/状态/context_id/run_id/耗时）；原始记录未覆盖。"),
            "runs": runtime_calls,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    layer_view = build_code_mcp_layer_view(records_by_experiment, runtime_calls, record_meta)
    layer_view["generated_at"] = generated_at
    (results / "code_mcp_calls.json").write_text(
        json.dumps(layer_view, ensure_ascii=False, indent=2), encoding="utf-8")

    verification = verify_code_calls(records_by_experiment, runtime_calls)
    (results / "code_call_verification.json").write_text(json.dumps({
        "generated_at": generated_at,
        "note": ("逐 run 核对代码层全部 MCP 工具调用的六项检查：完整性、顺序、call_id 唯一、"
                 "参数/返回值、独立数值验证、Context 生命周期；A 组无 SkillClient 不适用。"),
        "summary": summarize_verification(verification),
        "runs": verification,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    write_summary(summary)
    write_metrics_audit(summary)
    from . import cost
    cost.write_cost_report(reevaluated["records"], runtime_calls=runtime_calls)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="重新评估多轮 LLM-MCP 实验记录")
    parser.add_argument("--no-replay", action="store_true", help="跳过生成代码重放")
    args = parser.parse_args()
    summary = run(replay_code=not args.no_replay)
    print(json.dumps({
        "evaluation_version": summary.get("evaluation_version"),
        "source_records": summary.get("source_records"),
        "record_sources": summary.get("record_sources"),
        "call_layers": summary.get("call_layers"),
        "global_execute": summary.get("global_execute"),
        "source_version": summary.get("source_version"),
        "results_dir": str(REPORT_ROOT / "results"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
