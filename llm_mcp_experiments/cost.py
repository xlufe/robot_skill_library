"""成本统计：Token / 请求 / 分层 MCP 调用 / 技能调用 / 代码长度 / 耗时。

口径说明：
- Token 与耗时来自原始记录的 API usage 与计时；字符→Token 为近似估算（est）；
- 旧轮次记录没有逐请求 usage（``llm_requests``），对应字段标记为“未记录”，
  不以 0 填充；
- MCP 调用按层分开统计：LLM 对话层（原始记录 ``tool_calls``）与生成代码层
  （重放生成代码得到的完整 ``tool_calls``，或新记录的 ``code_tool_calls``）；
- 代码层完整工具调用由 evaluate 重放提供；旧记录只有 execute_skill 子集时，
  “代码层工具调用总数”标为未记录，execute_skill 次数仍可统计。
"""
from __future__ import annotations

import json
import time
from collections import defaultdict

from .config import REPORT_ROOT

CHARS_PER_TOKEN = 3.5


def _est_tokens(chars: int | None) -> float | None:
    if chars is None:
        return None
    if chars == 0:
        return 0.0
    return round(chars / CHARS_PER_TOKEN, 1)


def _mean(values) -> float | None:
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def _sum(values) -> float | None:
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    return round(sum(clean), 4)


def _record_key(record: dict) -> str:
    return f"{record.get('task_id')}__group{record.get('group')}__run{record.get('run')}"


def _is_execute_call(call: dict) -> bool:
    if call.get("tool_name"):
        return call.get("tool_name") == "execute_skill"
    return bool(call.get("skill_id"))


def _code_layer_calls(record: dict, runtime_calls: dict | None) -> tuple[list[dict] | None, str]:
    """返回 (代码层全部工具调用, 来源)；None 表示旧记录未记录完整工具调用。"""
    key = _record_key(record)
    if runtime_calls is not None and key in runtime_calls:
        return list((runtime_calls.get(key) or {}).get("tool_calls") or []), "replay"
    recorded = record.get("code_tool_calls")
    if isinstance(recorded, list):
        return recorded, "record"
    if not (record.get("generated_code") or ""):
        return [], "none"
    return None, "legacy_partial"


def record_cost(record: dict, runtime_calls: dict | None = None) -> dict:
    """单条运行的成本明细（字段缺失时为 None，不做虚构/补零）。"""
    token = record.get("token_usage") or {}
    tool_calls = record.get("tool_calls") or []
    requests = record.get("llm_requests") or []
    message_chars = record.get("message_chars")
    if not message_chars:
        message_chars = len(json.dumps(record.get("messages") or [], ensure_ascii=False))
    generated_code = record.get("generated_code") or ""
    total_tokens = token.get("total_tokens")
    execution_time = record.get("execution_time_s")

    metadata_chars = 0
    llm_execute_calls = 0
    for call in tool_calls:
        name = call.get("name")
        if name == "get_skill_metadata":
            metadata_chars += len(json.dumps(call.get("result") or {}, ensure_ascii=False))
        elif name == "execute_skill":
            llm_execute_calls += 1

    code_calls, code_source = _code_layer_calls(record, runtime_calls)
    legacy_execute = [call for call in (record.get("code_mcp_calls") or [])
                      if _is_execute_call(call)]
    if code_calls is None:
        code_execute_calls = len(legacy_execute)
        code_tool_calls = None
    else:
        code_execute_calls = sum(1 for call in code_calls if _is_execute_call(call))
        code_tool_calls = len(code_calls)
    llm_tool_calls = len(tool_calls)
    skill_execute_calls = llm_execute_calls + code_execute_calls
    mcp_calls_total = (llm_tool_calls + code_tool_calls
                       if code_tool_calls is not None else None)
    request_count = len(requests) if requests else None
    return {
        "task_id": record.get("task_id"),
        "experiment": record.get("experiment"),
        "group": record.get("group"),
        "run": record.get("run"),
        "record_source": record.get("record_source"),
        "total_tokens": total_tokens,
        "prompt_tokens": token.get("prompt_tokens"),
        "completion_tokens": token.get("completion_tokens"),
        "request_count": request_count,
        "request_detail_recorded": bool(requests),
        "tokens_per_request": (round(total_tokens / request_count, 1)
                               if total_tokens and request_count else None),
        "tool_schema_chars": record.get("tools_schema_chars"),
        "tool_schema_tokens_est": _est_tokens(record.get("tools_schema_chars"))
        if record.get("tools_schema_chars") else None,
        "metadata_chars": metadata_chars,
        "metadata_tokens_est": _est_tokens(metadata_chars),
        "history_chars": message_chars,
        "history_tokens_est": _est_tokens(message_chars),
        "llm_tool_calls": llm_tool_calls,
        "llm_execute_skill_calls": llm_execute_calls,
        "code_tool_calls": code_tool_calls,
        "code_execute_skill_calls": code_execute_calls,
        "code_layer_call_source": code_source,
        "mcp_calls": mcp_calls_total,
        "mcp_calls_llm": llm_tool_calls,
        "mcp_calls_code": code_tool_calls,
        "mcp_calls_total": mcp_calls_total,
        "skill_execute_calls": skill_execute_calls,
        "generated_code_chars": len(generated_code),
        "generated_code_lines": generated_code.count("\n") + 1 if generated_code else 0,
        "execution_time_s": execution_time,
        "tokens_per_skill_call": round(total_tokens / skill_execute_calls, 2)
        if total_tokens and skill_execute_calls else None,
        "time_per_skill_call_s": round(execution_time / skill_execute_calls, 4)
        if execution_time and skill_execute_calls else None,
    }


def summarize(records_by_experiment: dict[str, list[dict]],
              runtime_calls: dict | None = None) -> dict:
    rows = []
    for experiment, records in records_by_experiment.items():
        for record in records:
            rows.append(record_cost(record, runtime_calls))
    by_block: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_block[(row["experiment"], row["group"])].append(row)

    blocks: dict[str, dict] = {}
    for (experiment, group), block_rows in sorted(by_block.items()):
        detail_rows = [row for row in block_rows if row["request_detail_recorded"]]
        code_tool_known = all(row["code_tool_calls"] is not None for row in block_rows)
        blocks.setdefault(experiment, {})[group] = {
            "runs": len(block_rows),
            "total_tokens": _sum(row["total_tokens"] for row in block_rows),
            "mean_tokens": _mean(row["total_tokens"] for row in block_rows),
            "mean_prompt_tokens": _mean(row["prompt_tokens"] for row in block_rows),
            "mean_completion_tokens": _mean(row["completion_tokens"] for row in block_rows),
            "request_count": _sum(row["request_count"] for row in block_rows),
            "mean_requests_per_run": _mean(row["request_count"] for row in block_rows),
            "records_with_request_detail": len(detail_rows),
            "records_missing_request_detail": len(block_rows) - len(detail_rows),
            "request_detail_coverage": round(len(detail_rows) / len(block_rows), 4)
            if block_rows else None,
            "mean_tokens_per_request": _mean(row["tokens_per_request"] for row in detail_rows),
            "mean_tool_schema_tokens_est": _mean(
                row["tool_schema_tokens_est"] for row in block_rows),
            "records_with_tool_schema": sum(
                1 for row in block_rows if row["tool_schema_chars"] is not None),
            "mean_metadata_tokens_est": _mean(row["metadata_tokens_est"] for row in block_rows),
            "mean_history_tokens_est": _mean(row["history_tokens_est"] for row in block_rows),
            "llm_tool_calls": sum(row["llm_tool_calls"] for row in block_rows),
            "llm_execute_skill_calls": sum(row["llm_execute_skill_calls"] for row in block_rows),
            "code_tool_calls": sum(row["code_tool_calls"] for row in block_rows)
            if code_tool_known else None,
            "code_tool_calls_known_runs": sum(
                1 for row in block_rows if row["code_tool_calls"] is not None),
            "code_execute_skill_calls": sum(row["code_execute_skill_calls"] for row in block_rows),
            "mcp_calls_total": _sum(row["mcp_calls_total"] for row in block_rows),
            "mcp_calls_llm": sum(row["mcp_calls_llm"] for row in block_rows),
            "mcp_calls_code": sum(row["code_tool_calls"] for row in block_rows)
            if code_tool_known else None,
            "skill_execute_calls": sum(row["skill_execute_calls"] for row in block_rows),
            "mean_tokens_per_skill_call": _mean(
                row["tokens_per_skill_call"] for row in block_rows),
            "mean_time_per_skill_call_s": _mean(
                row["time_per_skill_call_s"] for row in block_rows),
            "mean_generated_code_chars": _mean(
                row["generated_code_chars"] for row in block_rows),
            "mean_generated_code_lines": _mean(
                row["generated_code_lines"] for row in block_rows),
            "mean_execution_time_s": _mean(row["execution_time_s"] for row in block_rows),
            "total_execution_time_s": _sum(row["execution_time_s"] for row in block_rows),
        }

    tradeoff: dict[str, dict] = {}
    for experiment, groups in blocks.items():
        if "A" not in groups or "B" not in groups:
            continue
        a, b = groups["A"], groups["B"]

        def _diff(key: str, digits: int = 2):
            value_a, value_b = a.get(key), b.get(key)
            if value_a is None or value_b is None:
                return None
            return round(value_b - value_a, digits)

        tradeoff[experiment] = {
            "mcp_overhead_tokens": _diff("mean_tokens"),
            "mcp_overhead_time_s": _diff("mean_execution_time_s", 4),
            "mcp_overhead_requests": _diff("mean_requests_per_run"),
            "mcp_overhead_tool_calls": _diff("mcp_calls_total"),
            "note": ("B 组相对 A 组的观测差值（同任务同模型），包含技能检索、metadata 读取"
                     "与 MCP 往返；None 表示该侧记录缺少对应明细。"),
        }
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chars_per_token": CHARS_PER_TOKEN,
        "note": ("Token/字符换算为近似估算，字段带 est 后缀；总 tokens 与耗时来自 API usage "
                 "与计时，可从记录重算。旧记录无逐请求 usage 时标为未记录，不填 0。"),
        "experiments": blocks,
        "ab_tradeoff": tradeoff,
    }


def _fmt(value, *, suffix: str = "") -> str:
    if value is None:
        return "未记录"
    return f"{value}{suffix}"


def _request_field(block: dict, key: str) -> str:
    """逐请求相关字段：没有明细时明确标未记录。"""
    value = block.get(key)
    if not block.get("records_with_request_detail"):
        return "未记录"
    coverage = (f"（{block.get('records_with_request_detail')}/{block.get('runs')} run 有逐请求明细）")
    if value is None:
        return f"未记录{coverage}"
    return f"{value}{coverage}"


def write_cost_report(records_by_experiment: dict[str, list[dict]],
                      runtime_calls: dict | None = None) -> dict:
    summary = summarize(records_by_experiment, runtime_calls)
    results = REPORT_ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "cost_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 实验成本统计", "",
             "> 全部数字可从原始记录重算；字符→Token 为近似估算（`est`，换算比 "
             f"{summary['chars_per_token']} 字符/Token）。旧记录缺失逐请求 Token 数据"
             "标为“未记录”，不填 0。", ""]
    for experiment, groups in summary["experiments"].items():
        lines += [f"## {experiment}", "",
                  "| 指标 | A 组（无技能库） | B 组（技能库） |",
                  "|---|---|---|"]
        request_keys = {"request_count", "mean_requests_per_run", "mean_tokens_per_request",
                        "mean_tool_schema_tokens_est"}
        keys = [
            ("runs", "运行次数"),
            ("total_tokens", "总 Token"),
            ("mean_tokens", "平均每次运行 Token"),
            ("mean_prompt_tokens", "平均 prompt Token"),
            ("mean_completion_tokens", "平均 completion Token"),
            ("request_count", "LLM 请求总数"),
            ("mean_requests_per_run", "平均每次运行请求数"),
            ("mean_tokens_per_request", "平均每个 LLM 请求 Token"),
            ("mean_tool_schema_tokens_est", "工具描述 Token/次（est）"),
            ("mean_metadata_tokens_est", "Metadata Token/次（est）"),
            ("mean_history_tokens_est", "对话历史 Token/次（est）"),
            ("llm_tool_calls", "LLM 对话层工具调用次数"),
            ("llm_execute_skill_calls", "LLM 对话层 execute_skill 次数"),
            ("code_tool_calls", "生成代码层工具调用次数"),
            ("code_execute_skill_calls", "生成代码层 execute_skill 次数"),
            ("mcp_calls_total", "MCP 调用合计（两层）"),
            ("skill_execute_calls", "技能执行调用次数（两层合计）"),
            ("mean_tokens_per_skill_call", "平均每次技能调用 Token"),
            ("mean_time_per_skill_call_s", "平均每次技能调用耗时(s)"),
            ("mean_generated_code_chars", "生成代码平均字符数"),
            ("mean_generated_code_lines", "生成代码平均行数"),
            ("mean_execution_time_s", "平均完成时间(s)"),
            ("total_execution_time_s", "总完成时间(s)"),
        ]
        for key, label in keys:
            a = groups.get("A", {})
            b = groups.get("B", {})
            if key in request_keys:
                a_text = _request_field(a, key) if a else "—"
                b_text = _request_field(b, key) if b else "—"
            else:
                a_text = _fmt(a.get(key)) if a else "—"
                b_text = _fmt(b.get(key)) if b else "—"
            lines.append(f"| {label} (`{key}`) | {a_text} | {b_text} |")
        lines.append("")
    if summary["ab_tradeoff"]:
        lines += ["## 算法复用收益 vs MCP 接入开销（同任务 A/B 差值）", "",
                  "| 实验 | 额外 Token（B−A） | 额外耗时 s（B−A） | 额外请求数（B−A） | 额外 MCP 调用（B−A） |",
                  "|---|---|---|---|---|"]
        for experiment, item in summary["ab_tradeoff"].items():
            lines.append(
                f"| {experiment} | {_fmt(item['mcp_overhead_tokens'])} | "
                f"{_fmt(item['mcp_overhead_time_s'])} | "
                f"{_fmt(item['mcp_overhead_requests'])} | "
                f"{_fmt(item['mcp_overhead_tool_calls'])} |")
        lines += ["", "> 额外 Token/耗时主要是技能检索、`get_skill_metadata` 与 MCP 往返；"
                      "返工减少与数值正确率提升见 `results/summary.md`。"
                      "生成代码层调用次数来自重放完整日志（旧记录运行期只记录 execute_skill）。", ""]
    (results / "cost.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
