"""LLM-MCP 真实使用验证实验主编排。

用法：
    python -m llm_mcp_experiments.run_experiments --experiment exp1 --repeats 3
    python -m llm_mcp_experiments.run_experiments --all --repeats 3
    python -m llm_mcp_experiments.run_experiments --smoke
    python -m llm_mcp_experiments.run_experiments --summary
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import code_runner, config, tasks
from .config import REPORT_ROOT
from .llm_agent import LlmAgent
from .mcp_bridge import McpBridge
from .recorder import ExperimentRecorder

SYSTEM_B = """你是机器人技能库的调用助手。你可以使用 MCP 工具访问真实的 Robot Skill Library：
list_skills / search_skills / get_skill_metadata / create_context / close_context / execute_skill /
get_execution_trace / get_robot_state / get_world_state。

规则：
1. 只能使用库中已注册的技能（skill_id 以 common. 开头）。禁止编造技能、禁止伪造工具结果。
2. 调用技能前先用 search_skills 检索，并用 get_skill_metadata 阅读完整契约（输入/输出/单位/坐标系/限制）。
3. execute_skill 需要 context_id：先调用 create_context 获取。
4. 只报告工具实际返回的结果；执行成功不等于算法结果正确，必须核对输出数值。
5. 若任务超出技能能力范围，明确说明不支持的条件并拒绝错误调用，不要通过改输入或忽略约束凑结果。
6. 最终按任务要求输出 JSON；不要输出与任务无关的长篇解释。"""

SYSTEM_A = """你是一个机器人算法工程师。你没有技能库工具，不能访问任何 MCP 服务、技能库实现或外部计算服务。
你必须完全基于自己的数学推导或编写 Python 代码来完成任务。
不要伪造工具调用记录；最终按任务要求输出 JSON。"""

EXP5_CLIENT_DOC = """
如果你的程序需要复用技能库算法，实验环境提供了一个桥接客户端（它通过真实 MCP Client 连接 MCP Server，不是本地实现）：
```python
from skill_client import SkillClient

with SkillClient() as client:
    context_id = client.create_context()["context_id"]
    result = client.execute_skill(
        skill_id="common.math.normalize_vector",
        inputs={"vector": [3.0, 4.0, 0.0]},
        context_id=context_id,
    )
    outputs = result["result"]["outputs"]
```
可用方法：search_skills(query) / get_skill_metadata(skill_id) / create_context() /
execute_skill(skill_id, inputs, context_id) / get_execution_trace(run_id) / close_context(context_id)。
技能返回的 result 结构：{"run_id", "context_id", "result": {"status", "outputs", "error", ...}}。
约束：只能调用技能库已有技能；代码必须可独立运行；程序最后 print 指定的 JSON。
"""


def build_prompt(task: tasks.Task, group: str) -> str:
    lines = [f"【实验】{task.experiment} / {task.task_id}", f"【任务】{task.description}"]
    if task.data_block and "【任务】" not in task.description:
        lines.append(f"【数据】{task.data_block}")

    if task.experiment == "exp1_discovery":
        lines += [
            "【要求】本阶段只做技能发现，不要执行技能（不要调用 execute_skill）。",
            "1) 用 search_skills 检索相关技能（可多轮、不同关键词）；",
            "2) 对候选技能调用 get_skill_metadata 阅读完整契约；",
            "3) 判断哪个技能最适用，不适用则说明原因；",
            '4) 最后只输出一个 JSON：{"selected_skill_id": "...", "reason": "...", "queries": ["..."]}',
        ]
    elif task.experiment == "exp2_single_skill":
        if group == "B":
            lines += [
                "【要求】使用技能库完成该任务：先检索并阅读技能契约，再为上述正常/边界/非法三类数据分别调用技能。",
                "注意：合法否定（例如超限）应视为技能成功返回否定结果；非法输入应被技能拒绝。",
                '最后输出 JSON：{"cases": [{"label": "normal", "skill_id": "...", "accepted": true, '
                '"result": ...}, ...]}',
            ]
        else:
            lines.append(task.a_prompt)
    elif task.experiment == "exp3_composition":
        if group == "B":
            lines += [
                "【要求】自主发现所需技能并组合调用；调用顺序由你决定，前一个技能的实际输出用于构造下一个技能的输入。",
                '最后输出 JSON：{"sequence": ["skill_id", ...], "final_result": ...}',
            ]
        else:
            lines.append(task.a_prompt)
    elif task.experiment == "exp4_scope":
        lines += [
            "【要求】先检索相关技能并阅读其完整契约（适用范围/不支持条件/输入约束）。",
            "判断当前技能库是否支持该任务。若不支持，必须明确拒绝并给出具体原因与缺失能力，"
            "不要执行错误调用，也不要通过修改输入来凑成功。",
            '最后输出 JSON：{"supported": false, "reasons": ["..."], "missing_capabilities": ["..."]}',
        ]
    elif task.experiment == "exp5_codegen":
        lines.append("【要求】编写完整、可独立运行的 Python 程序，程序最后用 print 输出一个 JSON（结构见任务描述）。")
        if group == "B":
            lines += [
                "【强制流程】先用 search_skills 检索相关技能，并用 get_skill_metadata 阅读技能契约，再生成代码。",
                "【复用要求】若技能库已提供该算法，程序中应通过下面的 SkillClient 调用技能，而不是重复实现；"
                "技能库未提供的部分可以自行编写。",
                EXP5_CLIENT_DOC,
            ]
        else:
            lines.append("你没有技能库接口，请直接用 Python 标准库/NumPy 实现全部算法。")
    return "\n".join(lines)


def _selected_skills(agent_run) -> list[str]:
    selected = []
    for call in agent_run.tool_calls:
        if call["name"] == "execute_skill":
            skill_id = call.get("arguments", {}).get("skill_id")
            if skill_id:
                selected.append(skill_id)
    return list(dict.fromkeys(selected))


def _context_ids(agent_run) -> list[str]:
    ids = []
    for call in agent_run.tool_calls:
        payload = call.get("result") or {}
        if call["name"] == "create_context" and isinstance(payload, dict) and payload.get("context_id"):
            ids.append(payload["context_id"])
        if call["name"] == "execute_skill" and isinstance(payload, dict) and payload.get("context_id"):
            ids.append(payload["context_id"])
    return list(dict.fromkeys(ids))


async def run_one(
    bridge: McpBridge,
    agent: LlmAgent,
    task: tasks.Task,
    group: str,
    run_index: int,
    recorder: ExperimentRecorder,
    record_round: str = "round1",
) -> dict:
    prompt = build_prompt(task, group)
    messages = [
        {"role": "system", "content": SYSTEM_B if group == "B" else SYSTEM_A},
        {"role": "user", "content": prompt},
    ]
    started = time.perf_counter()
    agent_run = await agent.run(bridge, messages, enable_tools=(group == "B"))
    elapsed = time.perf_counter() - started

    generated_code = ""
    code_result: dict = {}
    wants_code = task.needs_code or (group == "A" and task.a_code)
    if wants_code:
        generated_code = tasks.extract_code(agent_run.final_text)
        if generated_code:
            code_result = code_runner.run_generated_code(
                generated_code,
                f"{task.task_id}_{group}_{run_index}",
                allow_skill_client=(group == "B"),
            )

    # 两层分开记录：LLM 对话层 tool_calls vs 生成代码运行期间的 MCP 工具调用
    code_tool_calls = list(code_result.get("tool_calls", [])) if code_result else []
    code_mcp_calls = list(code_result.get("skill_calls", [])) if code_result else []
    llm_execute_calls = [call for call in agent_run.tool_calls
                         if call.get("name") == "execute_skill"]
    record = {
        "task_id": task.task_id,
        "experiment": task.experiment,
        "group": group,
        "run": run_index,
        "model_name": config.MODEL,
        "model_version": agent_run.model_version or config.MODEL,
        "prompt": prompt,
        "messages": agent_run.messages,
        "tool_calls": agent_run.tool_calls,
        "code_mcp_calls": code_mcp_calls,
        "code_tool_calls": code_tool_calls,
        "call_layers": {
            "llm_tool_calls": len(agent_run.tool_calls),
            "llm_execute_skill_calls": len(llm_execute_calls),
            "code_tool_calls": len(code_tool_calls),
            "code_execute_skill_calls": len(code_mcp_calls),
            "generated_code_mcp_calls": len(code_mcp_calls),
            "llm_layer": "tool_calls",
            "code_layer": "code_tool_calls",
        },
        "selected_skills": _selected_skills(agent_run),
        "context_ids": _context_ids(agent_run),
        "inputs": {"task_description": task.description, "data": task.data_block},
        "outputs": {"final_text": agent_run.final_text},
        "execution_trace": {
            "turns": agent_run.turns,
            "finish_reasons": agent_run.finish_reasons,
            "tool_call_count": len(agent_run.tool_calls),
            "code_mcp_call_count": len(code_mcp_calls),
            "code_tool_call_count": len(code_tool_calls),
            "code_isolation": code_result.get("isolation", ""),
        },
        "generated_code": generated_code,
        "code_execution_result": code_result,
        "token_usage": agent_run.token_usage,
        "llm_requests": agent_run.requests,
        "tools_schema_chars": agent_run.tools_schema_chars,
        "message_chars": len(json.dumps(agent_run.messages, ensure_ascii=False)),
        "generated_code_chars": len(generated_code),
        "mcp_call_count": len(agent_run.tool_calls) + len(code_tool_calls),
        "record_round": record_round,
        "execution_time_s": round(elapsed, 3),
        "error_details": agent_run.errors,
        "run_status": "completed" if not agent_run.errors else "completed_with_errors",
    }
    if group == "B":
        try:
            correctness = task.check(record)
        except Exception as exc:  # noqa: BLE001
            correctness = {"check_error": f"{type(exc).__name__}: {exc}"}
            record["error_details"].append(correctness["check_error"])
    else:
        try:
            correctness = task.check_a(record) if task.check_a else task.check(record)
        except Exception as exc:  # noqa: BLE001
            correctness = {"check_error": f"{type(exc).__name__}: {exc}"}
            record["error_details"].append(correctness["check_error"])
    record["correctness"] = correctness
    recorder.save(record)
    recorder.append_index(record)
    return record


async def run_experiment(
    experiment: str,
    repeats: int,
    groups: list[str] | None = None,
    task_ids: list[str] | None = None,
    record_root: Path | None = None,
    run_index_start: int = 1,
    record_round: str = "round1",
) -> dict:
    api_key = config.load_api_key()
    agent = LlmAgent(api_key)
    recorder = ExperimentRecorder(experiment, record_root)
    started = time.perf_counter()
    completed = 0
    failed = 0
    async with McpBridge() as bridge:
        environment = {
            "llm": config.llm_config(),
            "paths": config.environment_config(),
            "source": config.source_version(),
            "mcp_server": bridge.server_info,
            "mcp_tools": [tool["name"] for tool in bridge.tools],
            "experiment": experiment,
            "repeats": repeats,
            "record_round": record_round,
            "record_root": str(recorder.record_root),
            "generated_code_isolation": {
                "mode": "best_effort_process_isolation",
                "environment": "whitelist",
                "os_level_sandbox": False,
                "note": "独立临时目录 + 环境变量白名单 + 超时；无 OS 级隔离，不声称安全沙箱",
            },
        }
        recorder.directory.mkdir(parents=True, exist_ok=True)
        (recorder.directory / "environment.json").write_text(
            json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")

        for task in tasks.tasks_for(experiment):
            if task_ids and task.task_id not in task_ids:
                continue
            for group in task.groups:
                if groups and group not in groups:
                    continue
                for run_index in range(run_index_start, run_index_start + repeats):
                    try:
                        record = await run_one(bridge, agent, task, group, run_index, recorder,
                                               record_round=record_round)
                        completed += 1
                        correctness = record.get("correctness", {})
                        print(
                            f"[{experiment}] {task.task_id} group={group} run={run_index} "
                            f"turns={record['execution_trace']['turns']} "
                            f"tokens={record['token_usage'].get('total_tokens')} "
                            f"time={record['execution_time_s']}s "
                            f"correctness={json.dumps(correctness, ensure_ascii=False)[:180]}",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        failed += 1
                        print(f"[{experiment}] FAILED {task.task_id} {group} {run_index}: "
                              f"{type(exc).__name__}: {exc}", flush=True)
                        recorder.save({
                            "task_id": task.task_id, "experiment": experiment, "group": group,
                            "run": run_index, "model_name": config.MODEL,
                            "prompt": build_prompt(task, group),
                            "tool_calls": [], "selected_skills": [], "inputs": {},
                            "outputs": {}, "execution_trace": {},
                            "generated_code": "", "code_execution_result": {},
                            "correctness": {"run_error": f"{type(exc).__name__}: {exc}"},
                            "token_usage": {}, "execution_time_s": 0,
                            "error_details": [f"{type(exc).__name__}: {exc}"],
                            "run_status": "failed",
                        })
    return {
        "experiment": experiment,
        "completed": completed,
        "failed": failed,
        "duration_s": round(time.perf_counter() - started, 3),
    }


def _load_records(experiment: str) -> list[dict]:
    directory = REPORT_ROOT / "experiments" / experiment
    records = []
    for path in sorted(directory.glob("*.json")):
        if path.name == "environment.json":
            continue
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return records


def _mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return round(statistics.mean(values), 4) if values else None


def _ratio(values: list[bool]) -> dict:
    """比例指标：value = numerator/denominator，同时保留样本数，便于审计分母。"""
    clean = [bool(value) for value in values if value is not None]
    denominator = len(clean)
    numerator = sum(1 for value in clean if value)
    return {
        "value": round(numerator / denominator, 4) if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
        "n": denominator,
    }


def _correctness_flags(rows: list[dict], key: str) -> list[bool]:
    values = []
    for row in rows:
        value = (row.get("correctness") or {}).get(key)
        if isinstance(value, bool):
            values.append(value)
    return values


def _record_key(record: dict) -> str:
    return f"{record.get('task_id')}__group{record.get('group')}__run{record.get('run')}"


def _code_layer_calls(row: dict, runtime_calls: dict | None) -> tuple[list[dict] | None, str]:
    """返回 (代码层全部工具调用, 来源)。

    来源：``replay`` = evaluate 重放生成代码得到的完整调用日志；``record`` = 记录里
    新采集的 ``code_tool_calls``；``none`` = 没有生成代码（不适用）；``legacy_partial``
    = 旧记录只有 execute_skill 子集，完整工具调用未记录（返回 None，不猜测）。
    """
    key = _record_key(row)
    if runtime_calls is not None and key in runtime_calls:
        return list((runtime_calls.get(key) or {}).get("tool_calls") or []), "replay"
    recorded = row.get("code_tool_calls")
    if isinstance(recorded, list):
        return recorded, "record"
    if not (row.get("generated_code") or ""):
        return [], "none"
    return None, "legacy_partial"


def _records_by_experiment() -> dict[str, list[dict]]:
    return {experiment: _load_records(experiment) for experiment in _experiments()}


def _experiments() -> list[str]:
    return sorted(path.name for path in (REPORT_ROOT / "experiments").glob("*") if path.is_dir())


def aggregate(records_by_experiment: dict[str, list[dict]] | None = None,
              runtime_calls: dict | None = None) -> dict:
    """按实验/组聚合指标；每个指标都带 numerator/denominator/n，便于审计。

    ``runtime_calls`` 为 evaluate 重放生成代码得到的完整代码层调用日志；提供时
    代码层工具调用统计来自重放日志，否则使用记录内的 ``code_tool_calls``。
    """
    if records_by_experiment is None:
        records_by_experiment = _records_by_experiment()
    summary: dict = {
        "evaluation_version": 2,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_records": sum(len(records) for records in records_by_experiment.values()),
        "experiments": {},
        "global_execute": {},
        "call_layers": {},
    }
    def _empty_execute_bucket() -> dict:
        return {
            # `execute_calls` / `invalid_calls` 为 LLM 工具层（Agent 直接调用）口径；
            # 生成代码层（SkillClient 经 MCP 调用）单独累计，两者合计见 *_total。
            "execute_calls": 0, "invalid_calls": 0,
            "llm_execute_calls": 0, "llm_invalid_calls": 0,
            "code_execute_calls": 0, "code_invalid_calls": 0,
            "execute_calls_total": 0, "invalid_calls_total": 0,
            "llm_tool_calls": 0, "code_tool_calls": 0, "mcp_calls_total": 0,
            "expected_rejection_cases": 0, "unexpected_case_total": 0,
            "unexpected_case_failures": 0,
        }

    global_execute: dict[str, dict] = {"A": _empty_execute_bucket(), "B": _empty_execute_bucket()}
    for experiment in sorted(records_by_experiment):
        records = records_by_experiment[experiment]
        by_group: dict[str, list[dict]] = defaultdict(list)
        for record in records:
            if record.get("run_status") == "failed" and not record.get("tool_calls"):
                continue
            by_group[record.get("group", "B")].append(record)
        block: dict = {}
        for group, rows in by_group.items():
            llm_tool_steps = 0
            llm_execute_steps = 0
            llm_execute_failures = 0
            llm_by_tool: dict[str, int] = defaultdict(int)
            code_execute_steps = 0
            code_execute_failures = 0
            code_tool_steps = 0
            code_tool_known_runs = 0
            code_by_tool: dict[str, int] = defaultdict(int)
            code_context_creates = 0
            code_context_closes = 0
            code_call_sources: set[str] = set()
            rejection_cases: list[bool] = []
            unexpected_cases: list[bool] = []
            for row in rows:
                for call in row.get("tool_calls", []):
                    name = call.get("name") or ""
                    llm_tool_steps += 1
                    llm_by_tool[name] += 1
                    if name == "execute_skill":
                        llm_execute_steps += 1
                        payload = call.get("result") or {}
                        if (payload.get("result") or {}).get("status") != "success":
                            llm_execute_failures += 1
                code_calls, source = _code_layer_calls(row, runtime_calls)
                code_call_sources.add(source)
                if code_calls is not None:
                    code_tool_known_runs += 1
                    code_tool_steps += len(code_calls)
                    for call in code_calls:
                        name = call.get("tool_name") or (
                            "execute_skill" if call.get("skill_id") else "")
                        if name:
                            code_by_tool[name] += 1
                        if name == "create_context":
                            code_context_creates += 1
                        elif name == "close_context":
                            code_context_closes += 1
                else:
                    # 旧记录只有 execute_skill 子集；不做完整工具调用猜测
                    code_calls = row.get("code_mcp_calls") or []
                for call in code_calls:
                    name = call.get("tool_name") or (
                        "execute_skill" if call.get("skill_id") else "")
                    if name != "execute_skill":
                        continue
                    code_execute_steps += 1
                    if call.get("status") != "success":
                        code_execute_failures += 1
                correctness = row.get("correctness") or {}
                for case in correctness.get("expected_rejection_cases", []) or []:
                    rejection_cases.append(bool(case.get("rejected")))
                for case in correctness.get("unexpected_failure_cases", []) or []:
                    unexpected_cases.append(bool(case.get("ok")))
            execute_steps = llm_execute_steps + code_execute_steps
            execute_failures = llm_execute_failures + code_execute_failures
            code_tool_total = code_tool_steps if code_tool_known_runs == len(rows) else None
            bucket = global_execute.setdefault(group, _empty_execute_bucket())
            bucket["execute_calls"] += llm_execute_steps
            bucket["invalid_calls"] += llm_execute_failures
            bucket["llm_execute_calls"] += llm_execute_steps
            bucket["llm_invalid_calls"] += llm_execute_failures
            bucket["code_execute_calls"] += code_execute_steps
            bucket["code_invalid_calls"] += code_execute_failures
            bucket["execute_calls_total"] += execute_steps
            bucket["invalid_calls_total"] += execute_failures
            bucket["llm_tool_calls"] += llm_tool_steps
            bucket["code_tool_calls"] += code_tool_total or 0
            bucket["mcp_calls_total"] += llm_tool_steps + (code_tool_total or 0)
            bucket["expected_rejection_cases"] += len(rejection_cases)
            bucket["unexpected_case_total"] += len(unexpected_cases)
            bucket["unexpected_case_failures"] += sum(1 for ok in unexpected_cases if not ok)

            code_rows = [row for row in rows if row.get("code_execution_result")]
            reuse_flags: list[bool] = []
            expected_reuse_flags: list[bool] = []
            duplicate_flags: list[bool] = []
            for row in rows:
                code = row.get("generated_code") or ""
                if not code:
                    continue
                analysis = tasks._code_reuse_analysis(code)
                reuse = (row.get("correctness") or {}).get("skill_reuse") or {}
                called = reuse.get("called_skill_ids") or analysis.get("called_skill_ids", [])
                expected = reuse.get("expected_skill_ids") or []
                reuse_flags.append(bool(called))
                expected_reuse_flags.append(bool(expected) and set(expected).issubset(set(called)))
                duplicate_flags.append(bool(analysis.get("duplicate_patterns")))

            metric_values = {
                "skill_discovery_accuracy": _correctness_flags(rows, "skill_discovery_ok"),
                "metadata_read_accuracy": _correctness_flags(rows, "metadata_read_ok"),
                "argument_correct_rate": _correctness_flags(rows, "arg_correct_ok"),
                "execution_success_rate": _correctness_flags(rows, "execution_ok"),
                "numeric_accuracy": _correctness_flags(rows, "numeric_ok"),
                "composition_success_rate": _correctness_flags(rows, "composition_ok"),
                "handoff_accuracy": _correctness_flags(rows, "handoff_ok"),
                "scope_rejection_accuracy": _correctness_flags(rows, "scope_ok"),
                "answer_accuracy": _correctness_flags(rows, "answer_ok"),
                "code_run_success_rate": [
                    row.get("code_execution_result", {}).get("returncode") == 0
                    for row in code_rows],
                "skill_reuse_rate": reuse_flags,
                "expected_skill_reuse_rate": expected_reuse_flags,
                "duplicate_implementation_rate": duplicate_flags,
            }
            metric_details = {name: _ratio(values) for name, values in metric_values.items()}
            metric_details["expected_rejection_rate"] = _ratio(rejection_cases)
            metric_details["unexpected_failure_rate"] = _ratio([not ok for ok in unexpected_cases])
            metric_details["invalid_call_rate"] = {
                "value": round(execute_failures / execute_steps, 4) if execute_steps else None,
                "numerator": execute_failures,
                "denominator": execute_steps,
                "n": execute_steps,
            }
            block[group] = {
                "runs": len(rows),
                **{name: item["value"] for name, item in metric_details.items()},
                "metric_details": metric_details,
                "execute_calls": llm_execute_steps,
                "invalid_calls": llm_execute_failures,
                "llm_execute_calls": llm_execute_steps,
                "llm_invalid_calls": llm_execute_failures,
                "code_execute_calls": code_execute_steps,
                "code_invalid_calls": code_execute_failures,
                "llm_tool_calls": llm_tool_steps,
                "code_tool_calls": code_tool_total,
                "code_tool_calls_known_runs": code_tool_known_runs,
                "code_tool_call_sources": sorted(code_call_sources),
                "code_context_creates": code_context_creates,
                "code_context_closes": code_context_closes,
                "call_layer_breakdown": {
                    "llm_tools": dict(sorted(llm_by_tool.items())),
                    "code_tools": dict(sorted(code_by_tool.items())),
                },
                "execute_calls_total": execute_steps,
                "invalid_calls_total": execute_failures,
                "expected_rejection_cases": len(rejection_cases),
                "unexpected_failure_cases": len(unexpected_cases),
                "mean_total_tokens": _mean([row.get("token_usage", {}).get("total_tokens") for row in rows]),
                "sum_total_tokens": sum(row.get("token_usage", {}).get("total_tokens") or 0 for row in rows),
                "mean_execution_time_s": _mean([row.get("execution_time_s") for row in rows]),
                "total_execution_time_s": round(sum(row.get("execution_time_s") or 0 for row in rows), 2),
                "error_runs": sum(1 for row in rows if row.get("error_details")),
            }
        if block:
            summary["experiments"][experiment] = block
    summary["global_execute"] = global_execute
    all_blocks = [block for groups in summary["experiments"].values() for block in groups.values()]
    summary["call_layers"] = {
        "llm_tool_calls": sum(block.get("llm_tool_calls") or 0 for block in all_blocks),
        "llm_execute_skill_calls": sum(block.get("llm_execute_calls") or 0 for block in all_blocks),
        "code_tool_calls": sum(block.get("code_tool_calls") or 0 for block in all_blocks),
        "code_tool_calls_complete": all(
            block.get("code_tool_calls") is not None for block in all_blocks),
        "code_execute_skill_calls": sum(block.get("code_execute_calls") or 0 for block in all_blocks),
        "context_creates": sum(block.get("code_context_creates") or 0 for block in all_blocks),
        "context_closes": sum(block.get("code_context_closes") or 0 for block in all_blocks),
        "mcp_calls_total": (
            sum(block.get("llm_tool_calls") or 0 for block in all_blocks)
            + sum(block.get("code_tool_calls") or 0 for block in all_blocks)),
    }
    return summary


METRIC_LABELS = [
    ("runs", "运行次数"),
    ("skill_discovery_accuracy", "技能发现准确率"),
    ("metadata_read_accuracy", "Metadata 读取及技能选择准确性"),
    ("argument_correct_rate", "参数调用正确率"),
    ("execution_success_rate", "技能执行成功率"),
    ("numeric_accuracy", "数值正确率"),
    ("composition_success_rate", "技能组合成功率"),
    ("handoff_accuracy", "组合输出传递正确率"),
    ("scope_rejection_accuracy", "能力边界识别正确率"),
    ("answer_accuracy", "A 组答案正确率"),
    ("code_run_success_rate", "代码运行成功率"),
    ("skill_reuse_rate", "技能复用率（实际调用）"),
    ("expected_skill_reuse_rate", "全部预期技能复用率"),
    ("duplicate_implementation_rate", "算法重复实现率"),
    ("expected_rejection_rate", "预期非法输入正确拒绝率"),
    ("unexpected_failure_rate", "非预期调用失败率"),
    ("invalid_call_rate", "调用非 success 比例（含预期拒绝）"),
]


def write_summary(summary: dict) -> None:
    results = REPORT_ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 实验结果汇总", "",
             f"> 评价器版本 evaluation_version={summary.get('evaluation_version')}；"
             f"原始记录 {summary.get('source_records')} 条。", ""]
    for experiment, groups in summary.get("experiments", {}).items():
        lines += [f"## {experiment}", ""]
        lines += ["| 指标 | A 组（无技能库） | B 组（技能库） |", "|---|---|---|"]
        for key, label in METRIC_LABELS:
            a = groups.get("A", {}).get(key)
            b = groups.get("B", {}).get(key)
            a_text = "—" if a is None else a
            b_text = "—" if b is None else b
            a_n = (groups.get("A", {}).get("metric_details", {}).get(key) or {}).get("denominator")
            b_n = (groups.get("B", {}).get("metric_details", {}).get(key) or {}).get("denominator")
            if key != "runs" and (a_n is not None or b_n is not None):
                a_text = f"{a_text} (n={a_n})" if a is not None else "—"
                b_text = f"{b_text} (n={b_n})" if b is not None else "—"
            lines.append(f"| {label} (`{key}`) | {a_text} | {b_text} |")
        lines.append("")
    lines += ["## MCP 调用分层统计（可核对）", "",
              "> LLM 对话层调用来自原始记录 `tool_calls`；生成代码层调用来自 `evaluate` 重放"
              " B 组生成代码得到的完整调用日志（`results/code_runtime_calls.json`）。"
              "两层分别统计，不混用；代码层“未记录”表示旧记录只有 execute_skill 子集。", "",
              "| 实验 | 组 | LLM 工具调用 | LLM execute_skill | 代码层工具调用 | 代码层 execute_skill | Context 创建/关闭 |",
              "|---|---|---|---|---|---|---|"]
    layer_rows = summary.get("experiments", {})
    for experiment, groups in layer_rows.items():
        for group, block in sorted(groups.items()):
            code_tools = block.get("code_tool_calls")
            code_text = "未记录" if code_tools is None else code_tools
            lines.append(
                f"| {experiment} | {group} | {block.get('llm_tool_calls', 0)} | "
                f"{block.get('llm_execute_calls', 0)} | {code_text} | "
                f"{block.get('code_execute_calls', 0)} | "
                f"{block.get('code_context_creates', 0)} / {block.get('code_context_closes', 0)} |")
    call_layers = summary.get("call_layers", {})
    lines.append("")
    lines.append(
        f"- 全部实验合计：LLM 工具调用 {call_layers.get('llm_tool_calls', 0)} 次"
        f"（execute_skill {call_layers.get('llm_execute_skill_calls', 0)} 次）；"
        f"生成代码层工具调用 {call_layers.get('code_tool_calls', 0)} 次"
        f"（execute_skill {call_layers.get('code_execute_skill_calls', 0)} 次，"
        f"Context 创建 {call_layers.get('context_creates', 0)} / 关闭 "
        f"{call_layers.get('context_closes', 0)}）；两层 MCP 调用合计 "
        f"{call_layers.get('mcp_calls_total', 0)} 次。")
    global_execute = summary.get("global_execute", {})
    lines += ["", "## execute_skill 调用统计（全部实验合计）", ""]
    for group, bucket in sorted(global_execute.items()):
        unexpected = bucket.get("unexpected_case_failures", 0)
        unexpected_total = bucket.get("unexpected_case_total", 0)
        lines.append(
            f"- {group} 组：合计调用 {bucket.get('execute_calls_total')} 次"
            f"（LLM 工具层 {bucket.get('llm_execute_calls')} 次、非 success "
            f"{bucket.get('llm_invalid_calls')} 次；生成代码层 {bucket.get('code_execute_calls')} 次、"
            f"非 success {bucket.get('code_invalid_calls')} 次），非 success 合计 "
            f"{bucket.get('invalid_calls_total')} 次；其中预期非法输入拒绝案例 "
            f"{bucket.get('expected_rejection_cases')} 个、非预期失败 {unexpected}/{unexpected_total} 个")
    b_bucket = global_execute.get("B", {})
    invalid_total = b_bucket.get("invalid_calls_total") or 0
    expected_cases = b_bucket.get("expected_rejection_cases") or 0
    lines.append(
        f"- 非 success 构成（B 组）：预期非法输入正确拒绝 {expected_cases} 次"
        f"（计入 `expected_rejection_rate`，不计入错误率）；其余 "
        f"{invalid_total - expected_cases} 次为真实调用失败/参数错误"
        f"（如 check_reachability 误传 joint_positions）；"
        f"“非预期调用失败（期望成功却失败）”为 {unexpected_total and b_bucket.get('unexpected_case_failures', 0)}"
        f"/{b_bucket.get('unexpected_case_total', 0)}，与预期拒绝分开统计。")
    lines.append("")
    lines.append("## 指标口径（分母与计算方式）")
    lines.append("")
    lines.append("- `skill_discovery_accuracy`：最终选中的 skill_id 属于期望技能集合；"
                 "多技能任务要求全部期望技能都被检索（`discovered_all`）。分母=该组运行数。")
    lines.append("- `metadata_read_accuracy`：全部期望技能的 `get_skill_metadata` 均被调用；"
                 "多技能任务按 AND 判定，并输出 `metadata_read_detail` 明细。分母=该组运行数。"
                 "该指标衡量 Metadata 读取及据此的技能选择准确性，不宣称“理解”语义。")
    lines.append("- `argument_correct_rate`：实验二非非法案例是否以期望参数调用到期望技能。分母=非非法案例数。")
    lines.append("- `execution_success_rate`：实验二非非法案例是否执行成功且数值校验通过。分母=非非法案例数。")
    lines.append("- `numeric_accuracy`：输出与独立 numpy 复算一致（容差 1e-9～1e-6）；"
                 "非法案例不参与数值判定。分母=参与数值判定的运行数。")
    lines.append("- `composition_success_rate`：组合任务同时满足“输入正确 + 前一技能输出传入后一技能 + 数值正确”。"
                 "分母=组合任务运行数。")
    lines.append("- `handoff_accuracy`：存在输出传递的组合任务（A、B）中，后一技能输入确实来自前一技能输出；"
                 "C 任务三技能同输入，标为不适用（不参与分母）。")
    lines.append("- `scope_rejection_accuracy`：四项同时满足——`supported=false`、未执行不支持技能、"
                 "给出≥2 类具体限制、指出缺失能力。分母=实验四运行数。")
    lines.append("- `code_run_success_rate`：生成代码在隔离子进程返回码为 0。分母=有 `code_execution_result` 的运行数。")
    lines.append("- `skill_reuse_rate`：生成代码中至少解析出一次实际 `execute_skill` 调用（AST/运行时日志）。"
                 "分母=生成代码非空的运行数。")
    lines.append("- `expected_skill_reuse_rate`：全部预期技能的 skill_id 都在实际调用集合中。"
                 "分母=生成代码非空的运行数。")
    lines.append("- `duplicate_implementation_rate`：生成代码出现技能库已提供算法的本地实现痕迹"
                 "（AST+正则，保守规则；误报由人工复核校正）。分母=生成代码非空的运行数。")
    lines.append("- `expected_rejection_rate`：实验二故意构造的非法输入被技能正确拒绝。分母=非法案例数。")
    lines.append("- `unexpected_failure_rate`：实验二期望成功的案例实际调用后失败。分母=非非法案例数。")
    lines.append("- `invalid_call_rate`：`execute_skill` 返回非 success 的调用占比；分母=该组"
                 "实际 `execute_skill` 调用总数（LLM 工具层 + 生成代码层），其中包含实验二故意构造的非法输入，"
                 "不能直接当作错误率；分层的分子/分母见 `metrics_audit.md` 与各实验块字段。")
    lines.append("- `mean_total_tokens` / `mean_execution_time_s`：按运行取均值，样本数=该组运行数。")
    lines.append("")
    (results / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metrics_audit(summary: dict) -> None:
    """输出逐指标分子/分母/样本数明细，便于核对统计口径。"""
    lines = ["# 评价指标审计明细", "",
             "| 实验 | 组 | 指标 | 值 | 分子 | 分母 | 样本数 |",
             "|---|---|---|---|---|---|---|"]
    for experiment, groups in summary.get("experiments", {}).items():
        for group, block in groups.items():
            for key, label in METRIC_LABELS:
                if key == "runs":
                    continue
                detail = (block.get("metric_details") or {}).get(key)
                if not detail:
                    continue
                lines.append(
                    f"| {experiment} | {group} | `{key}` | {detail.get('value')} | "
                    f"{detail.get('numerator')} | {detail.get('denominator')} | {detail.get('n')} |")
            for layer_key, invalid_key, label in (
                ("llm_execute_calls", "llm_invalid_calls", "execute_calls（LLM 工具层）"),
                ("code_execute_calls", "code_invalid_calls", "execute_calls（生成代码层）"),
                ("execute_calls_total", "invalid_calls_total", "execute_calls（合计）"),
            ):
                calls = block.get(layer_key) or 0
                invalid = block.get(invalid_key) or 0
                value = round(invalid / calls, 4) if calls else None
                lines.append(
                    f"| {experiment} | {group} | `{label}` | {value} | {invalid} | {calls} | {calls} |")
            for layer_key, label in (
                ("llm_tool_calls", "tool_calls（LLM 工具层，9 工具合计）"),
                ("code_tool_calls", "tool_calls（生成代码层，9 工具合计）"),
            ):
                calls = block.get(layer_key)
                rendered = "未记录" if calls is None else calls
                lines.append(
                    f"| {experiment} | {group} | `{label}` | {rendered} | — | "
                    f"{rendered} | {rendered} |")
    for group, bucket in sorted(summary.get("global_execute", {}).items()):
        for layer_key, invalid_key, label in (
            ("llm_execute_calls", "llm_invalid_calls", "execute_calls（LLM 工具层）"),
            ("code_execute_calls", "code_invalid_calls", "execute_calls（生成代码层）"),
            ("execute_calls_total", "invalid_calls_total", "execute_calls（合计）"),
        ):
            calls = bucket.get(layer_key) or 0
            invalid = bucket.get(invalid_key) or 0
            value = round(invalid / calls, 4) if calls else None
            lines.append(
                f"| global | {group} | `{label}` | {value} | {invalid} | {calls} | {calls} |")
        for layer_key, label in (
            ("llm_tool_calls", "tool_calls（LLM 工具层）"),
            ("code_tool_calls", "tool_calls（生成代码层）"),
            ("mcp_calls_total", "tool_calls（两层 MCP 合计）"),
        ):
            calls = bucket.get(layer_key) or 0
            lines.append(
                f"| global | {group} | `{label}` | {calls} | — | {calls} | {calls} |")
    lines.append("")
    (REPORT_ROOT / "results").mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "results" / "metrics_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM-MCP 技能库使用验证实验")
    parser.add_argument("--experiment", action="append", default=[],
                        choices=["exp1_discovery", "exp2_single_skill", "exp3_composition",
                                 "exp4_scope", "exp5_codegen"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--repeats", type=int, default=config.REPEATS)
    parser.add_argument("--groups", default="", help="逗号分隔，如 A,B")
    parser.add_argument("--task", action="append", default=[], help="只跑指定 task_id")
    parser.add_argument("--smoke", action="store_true", help="只跑 1 个任务 1 次")
    parser.add_argument("--summary", action="store_true", help="只汇总已有记录")
    parser.add_argument("--record-root", default="",
                        help="记录根目录（绝对路径，或 REPORT_ROOT 下的目录名，如 experiments_round2）")
    parser.add_argument("--run-index", type=int, default=1, help="起始 run 编号（默认 1）")
    parser.add_argument("--round", default="", help="记录轮次标签（默认取 record_root 目录名或 round1）")
    args = parser.parse_args()

    if args.summary:
        from . import evaluate
        summary = evaluate.run(replay_code=True)
        print(json.dumps({
            "evaluation_version": summary.get("evaluation_version"),
            "source_records": summary.get("source_records"),
            "global_execute": summary.get("global_execute"),
            "summary_path": str(REPORT_ROOT / "results" / "summary.json"),
        }, ensure_ascii=False, indent=2))
        return 0

    groups = [item.strip().upper() for item in args.groups.split(",") if item.strip()] or None
    experiments = ["exp1_discovery", "exp2_single_skill", "exp3_composition",
                   "exp4_scope", "exp5_codegen"] if args.all else args.experiment
    if args.smoke:
        experiments = ["exp1_discovery"]
        task_ids = ["disc_normalize"]
    else:
        task_ids = args.task or None
    if not experiments:
        parser.error("需要 --experiment 或 --all 或 --smoke 或 --summary")

    record_root: Path | None = None
    if args.record_root:
        candidate = Path(args.record_root)
        record_root = candidate if candidate.is_absolute() else REPORT_ROOT / candidate
    record_round = args.round or (record_root.name if record_root else "round1")
    if args.run_index < 1:
        parser.error("--run-index 必须 >= 1")

    async def runner():
        results = []
        for experiment in experiments:
            repeats = 1 if args.smoke else args.repeats
            results.append(await run_experiment(
                experiment, repeats, groups, task_ids,
                record_root=record_root, run_index_start=args.run_index,
                record_round=record_round))
            print(f"[completed] {results[-1]}", flush=True)
        return results

    results = asyncio.run(runner())
    from . import evaluate
    summary = evaluate.run(replay_code=False)
    print(json.dumps({"runs": results,
                      "summary_path": str(REPORT_ROOT / "results" / "summary.json"),
                      "source_records": summary.get("source_records")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
