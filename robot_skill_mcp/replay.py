"""Independent offline MCP replay and stratified before/after statistics.

Stratifies metrics by ``tool`` and ``skill_id``, separating:
- execution count, MCP call success count, IK convergence count,
- latency (total / avg / p50 / max ms),
- response size (total / avg / max chars),
- search no-match queries, false-positive safety-stop/substring examples,
  and capability-boundary coverage.

Fixed offline replay validates interface, retrieval, and pure computation
behavior only; actual agent turns, token usage, and physical task success
rates require paired two-group experiments.
"""
from __future__ import annotations

import copy
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import catalog
from .service import SkillService

REPLAY_SCOPE_NOTE = (
    "Fixed offline replay validates MCP interface, retrieval, and pure computation behavior only; "
    "actual agent turns, token usage, and task success rate must be verified by paired two-group experiments."
)


def load_fixture(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def expand_call_arguments(call: dict[str, Any], robot_models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Expand $robot_model_ref back into raw robot_model without injecting defaults."""
    args = copy.deepcopy(call.get("arguments") or {})
    if call.get("tool") == "execute_skill":
        inp = args.get("inputs")
        if isinstance(inp, dict) and "$robot_model_ref" in inp:
            ref = inp.pop("$robot_model_ref")
            inp["robot_model"] = copy.deepcopy(robot_models[ref])
    return args


def _stats_for_numbers(values: list[float]) -> dict[str, float]:
    if not values:
        return {"total": 0.0, "avg": 0.0, "p50": 0.0, "max": 0.0}
    return {
        "total": round(float(sum(values)), 3),
        "avg": round(float(sum(values) / len(values)), 3),
        "p50": round(float(statistics.median(values)), 3),
        "max": round(float(max(values)), 3),
    }


def _classify_search_mismatches(
    seq: int,
    query: str,
    matched_skill_ids: list[str],
) -> tuple[bool, list[dict[str, Any]]]:
    """Identify safety-stop reset false positives and substring false positives."""
    text = (query or "").strip().lower()
    words = catalog._tokenize(text)
    is_reset_query = catalog._is_safety_stop_reset_query(text, words)
    mismatches: list[dict[str, Any]] = []
    if is_reset_query and matched_skill_ids:
        mismatches.append({
            "original_seq": seq,
            "query": query,
            "mismatch_type": "safety_stop_false_positive",
            "matched_skills": list(matched_skill_ids),
        })
    if "move" in words and "perception.remove_outliers" in matched_skill_ids:
        mismatches.append({
            "original_seq": seq,
            "query": query,
            "mismatch_type": "substring_false_positive_move_in_remove",
            "matched_skills": list(matched_skill_ids),
        })
    return is_reset_query, mismatches


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_tool_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_skill_exec: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_skill_meta: dict[str, list[dict[str, Any]]] = defaultdict(list)

    search_total = 0
    no_match_queries: list[dict[str, Any]] = []
    reset_query_count = 0
    capability_boundary_count = 0
    false_positives: list[dict[str, Any]] = []

    for rec in records:
        tool = rec["tool"]
        by_tool_raw[tool].append(rec)
        if tool == "execute_skill":
            sid = rec.get("skill_id") or "<unknown>"
            by_skill_exec[sid].append(rec)
        elif tool == "get_skill_metadata":
            sid = rec.get("skill_id") or "<unknown>"
            by_skill_meta[sid].append(rec)
        elif tool == "search_skills":
            search_total += 1
            query = rec.get("query") or ""
            matched = rec.get("matched_skills") or []
            if rec.get("match_mode") == "no_match" or not matched:
                no_match_queries.append({
                    "original_seq": rec["original_seq"],
                    "query": query,
                    "has_capability_boundary": bool(rec.get("has_capability_boundary")),
                })
            if rec.get("has_capability_boundary"):
                capability_boundary_count += 1
            is_reset, mismatches = _classify_search_mismatches(rec["original_seq"], query, matched)
            if is_reset:
                reset_query_count += 1
            false_positives.extend(mismatches)

    by_tool: dict[str, Any] = {}
    for tool, items in sorted(by_tool_raw.items()):
        unique_keys = {item["request_key"] for item in items}
        durs = [float(item["duration_ms"]) for item in items]
        sizes = [float(item["response_chars"]) for item in items]
        dur_stats = _stats_for_numbers(durs)
        size_stats = _stats_for_numbers(sizes)
        by_tool[tool] = {
            "call_count": len(items),
            "unique_request_count": len(unique_keys),
            "duplicate_request_count": len(items) - len(unique_keys),
            "cache_hit_count": sum(1 for item in items if item.get("cache_hit")),
            "total_duration_ms": dur_stats["total"],
            "avg_duration_ms": dur_stats["avg"],
            "p50_duration_ms": dur_stats["p50"],
            "max_duration_ms": dur_stats["max"],
            "total_response_chars": int(size_stats["total"]),
            "avg_response_chars": size_stats["avg"],
            "max_response_chars": int(size_stats["max"]),
        }

    by_skill_id: dict[str, Any] = {}
    for sid in sorted(set(by_skill_exec) | set(by_skill_meta)):
        exec_items = by_skill_exec.get(sid, [])
        meta_items = by_skill_meta.get(sid, [])
        durs = [float(item["duration_ms"]) for item in exec_items]
        sizes = [float(item["response_chars"]) for item in exec_items]
        dur_stats = _stats_for_numbers(durs)
        size_stats = _stats_for_numbers(sizes)
        by_skill_id[sid] = {
            "execute_count": len(exec_items),
            "mcp_success_count": sum(1 for item in exec_items if item.get("mcp_success")),
            "converged_count": sum(1 for item in exec_items if item.get("converged")),
            "unreachable_count": sum(1 for item in exec_items if item.get("outcome_category") == "unreachable"),
            "not_converged_count": sum(1 for item in exec_items if item.get("outcome_category") == "not_converged"),
            "error_count": sum(1 for item in exec_items if not item.get("mcp_success")),
            "cache_hit_count": sum(1 for item in exec_items if item.get("cache_hit")),
            "total_duration_ms": dur_stats["total"],
            "avg_duration_ms": dur_stats["avg"],
            "avg_response_chars": size_stats["avg"],
            "metadata_read_count": len(meta_items),
            "metadata_modes": [item.get("metadata_mode") for item in meta_items],
            "metadata_avg_response_chars": _stats_for_numbers(
                [float(item["response_chars"]) for item in meta_items]
            )["avg"],
        }

    return {
        "total_calls": len(records),
        "by_tool": by_tool,
        "by_skill_id": by_skill_id,
        "search_analysis": {
            "total_queries": search_total,
            "no_match_count": len(no_match_queries),
            "no_match_queries": no_match_queries,
            "safety_stop_reset_query_count": reset_query_count,
            "capability_boundary_count": capability_boundary_count,
            "false_positive_count": len(false_positives),
            "false_positive_examples": false_positives,
        },
        "scope_note": REPLAY_SCOPE_NOTE,
    }


def summarize_historical_baseline(fixture: dict[str, Any]) -> dict[str, Any]:
    """Compute stratified statistics from the recorded historical ('before') responses."""
    records: list[dict[str, Any]] = []
    for call in fixture["calls"]:
        tool = call["tool"]
        args = call.get("arguments") or {}
        outcome = call.get("historical_outcome") or {}
        req_key = json.dumps({"tool": tool, "arguments": args}, sort_keys=True, ensure_ascii=False)
        rec: dict[str, Any] = {
            "original_seq": call["original_seq"],
            "tool": tool,
            "request_key": req_key,
            "duration_ms": float(call.get("historical_duration_ms") or 0.0),
            "response_chars": int(call.get("historical_response_chars") or 0),
            "cache_hit": False,
        }
        if tool == "execute_skill":
            rec["skill_id"] = args.get("skill_id")
            rec["mcp_success"] = outcome.get("mcp_result_status") == "success"
            rec["converged"] = outcome.get("ik_status") == "CONVERGED" and outcome.get("converged") is True
            rec["outcome_category"] = "converged" if rec["converged"] else "not_converged"
        elif tool == "get_skill_metadata":
            rec["skill_id"] = args.get("skill_id")
            rec["metadata_mode"] = outcome.get("metadata_mode")
        elif tool == "search_skills":
            rec["query"] = args.get("query") or ""
            rec["match_mode"] = outcome.get("match_mode")
            rec["matched_skills"] = list(outcome.get("skill_ids") or [])
            rec["has_capability_boundary"] = False
        records.append(rec)
    summary = _aggregate_records(records)
    summary["label"] = "historical_baseline_before"
    return summary


def replay_fixture(
    fixture: dict[str, Any],
    *,
    execution_mode: str = "offline",
    enable_pure_cache: bool = True,
    include_execute_skill: bool = True,
) -> dict[str, Any]:
    """Replay the fixture's historical requests against the current SkillService."""
    service = SkillService(execution_mode=execution_mode, enable_pure_cache=enable_pure_cache)
    robot_models = fixture.get("robot_models") or {}
    active_context_id: str | None = None
    records: list[dict[str, Any]] = []

    try:
        for call in fixture["calls"]:
            tool = call["tool"]
            if tool == "execute_skill" and not include_execute_skill:
                continue
            args = expand_call_arguments(call, robot_models)
            req_key = json.dumps(
                {"tool": tool, "arguments": call.get("arguments") or {}},
                sort_keys=True,
                ensure_ascii=False,
            )

            t0 = time.perf_counter()
            if tool == "create_context":
                resp = service.create_context()
                active_context_id = resp["context_id"]
            elif tool == "list_skills":
                resp = service.list_skills(**args)
            elif tool == "search_skills":
                resp = service.search_skills(**args)
            elif tool == "get_skill_metadata":
                resp = service.get_skill_metadata(**args)
            elif tool == "execute_skill":
                if active_context_id is None:
                    active_context_id = service.create_context()["context_id"]
                resp = service.execute_skill(
                    args["skill_id"],
                    args["inputs"],
                    active_context_id,
                )
            else:
                raise ValueError(f"Unsupported tool in fixture: {tool}")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp_chars = len(json.dumps(resp, ensure_ascii=False))

            rec: dict[str, Any] = {
                "original_seq": call["original_seq"],
                "tool": tool,
                "request_key": req_key,
                "duration_ms": round(elapsed_ms, 3),
                "response_chars": resp_chars,
                "cache_hit": False,
            }
            if tool == "execute_skill":
                diag = resp.get("diagnostics") or {}
                layers = diag.get("status_layers") or {}
                rec["skill_id"] = args.get("skill_id")
                rec["mcp_success"] = bool(layers.get("mcp_call_succeeded"))
                rec["converged"] = bool(layers.get("numerical_converged"))
                rec["outcome_category"] = diag.get("outcome_category")
                rec["cache_hit"] = bool(diag.get("cache_hit"))
            elif tool == "get_skill_metadata":
                rec["skill_id"] = args.get("skill_id")
                rec["metadata_mode"] = resp.get("metadata_mode")
            elif tool == "search_skills":
                rec["query"] = args.get("query") or ""
                rec["match_mode"] = resp.get("match_mode")
                rec["matched_skills"] = [s.get("skill_id") for s in (resp.get("skills") or [])]
                rec["has_capability_boundary"] = "capability_boundary" in resp
            records.append(rec)
    finally:
        if active_context_id is not None:
            try:
                service.close_context(active_context_id)
            except LookupError:
                pass

    summary = _aggregate_records(records)
    summary["label"] = f"current_service_after(cache={enable_pure_cache})"
    summary["include_execute_skill"] = include_execute_skill
    return summary


def compare_before_after(baseline: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare stratified baseline ('before') vs replayed ('after') metrics."""
    tool_deltas: dict[str, Any] = {}
    all_tools = sorted(set(baseline["by_tool"]) | set(after["by_tool"]))
    for tool in all_tools:
        b = baseline["by_tool"].get(tool, {})
        a = after["by_tool"].get(tool, {})
        tool_deltas[tool] = {
            "before_calls": b.get("call_count", 0),
            "after_calls": a.get("call_count", 0),
            "after_cache_hits": a.get("cache_hit_count", 0),
            "before_total_duration_ms": b.get("total_duration_ms", 0.0),
            "after_total_duration_ms": a.get("total_duration_ms", 0.0),
            "before_avg_response_chars": b.get("avg_response_chars", 0.0),
            "after_avg_response_chars": a.get("avg_response_chars", 0.0),
        }

    bs = baseline["search_analysis"]
    as_ = after["search_analysis"]
    return {
        "before_label": baseline.get("label"),
        "after_label": after.get("label"),
        "tool_comparison": tool_deltas,
        "search_comparison": {
            "total_queries": as_["total_queries"],
            "before_no_match_count": bs["no_match_count"],
            "after_no_match_count": as_["no_match_count"],
            "before_false_positive_count": bs["false_positive_count"],
            "after_false_positive_count": as_["false_positive_count"],
            "before_capability_boundary_count": bs["capability_boundary_count"],
            "after_capability_boundary_count": as_["capability_boundary_count"],
            "before_false_positive_examples": bs["false_positive_examples"][:10],
            "after_false_positive_examples": as_["false_positive_examples"][:10],
        },
        "skill_comparison": {
            sid: {
                "before": baseline["by_skill_id"].get(sid),
                "after": after["by_skill_id"].get(sid),
            }
            for sid in sorted(set(baseline["by_skill_id"]) | set(after["by_skill_id"]))
        },
        "scope_note": REPLAY_SCOPE_NOTE,
    }
