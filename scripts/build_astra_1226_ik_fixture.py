#!/usr/bin/env python3
"""Extract minimal desensitized offline IK fixture from astra_1226_170609_with trace.

Read-only extraction of all 28 common.kinematics.inverse_kinematics_3d MCP calls.
Never fabricates missing values or copies secrets/full trace logs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "tests" / "fixtures" / "astra_1226_170609" / "ik_28_calls.json"

if os.name == "nt":
    TRACE_PATH = Path(
        r"\\wsl$\Ubuntu-26.04\home\xlufe\rll_full\RLL-agent\runs\astra_1226_170609_with\trace.jsonl"
    )
else:
    TRACE_PATH = Path(
        "/home/xlufe/rll_full/RLL-agent/runs/astra_1226_170609_with/trace.jsonl"
    )

SKILL_ID = "common.kinematics.inverse_kinematics_3d"
REDACTION_MARKERS = ("[redacted]", "<redacted>", "***redacted***")
TRUNCATION_MARKERS = ("... (truncated)", "<truncated>", "...[truncated]")


def _canonical_hash(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _scan_markers(obj: Any) -> tuple[bool, bool]:
    """Return (has_redaction, has_truncation) across nested structures."""
    redacted = False
    truncated = False
    if isinstance(obj, str):
        low = obj.lower()
        if any(m in low for m in REDACTION_MARKERS):
            redacted = True
        if any(m in low for m in TRUNCATION_MARKERS) or low == "...":
            truncated = True
        return redacted, truncated
    if isinstance(obj, list):
        for item in obj:
            r, t = _scan_markers(item)
            redacted = redacted or r
            truncated = truncated or t
        return redacted, truncated
    if isinstance(obj, dict):
        for v in obj.values():
            r, t = _scan_markers(v)
            redacted = redacted or r
            truncated = truncated or t
        return redacted, truncated
    return False, False


def _joint_units(model_dict: dict[str, Any]) -> list[str]:
    joints = model_dict.get("joints") or []
    units: list[str] = []
    for j in joints:
        jtype = str(j.get("joint_type", "revolute")).lower()
        units.append("m" if jtype == "prismatic" else "rad")
    return units


def _check_completeness(inputs: dict[str, Any]) -> dict[str, Any]:
    redacted, truncated = _scan_markers(inputs)
    missing: list[str] = []
    rm = inputs.get("robot_model")
    if not isinstance(rm, dict) or not rm.get("joints") or not rm.get("joint_names"):
        missing.append("robot_model")
    tp = inputs.get("target_pose")
    if not isinstance(tp, dict):
        missing.append("target_pose")
    else:
        for f in ("position", "orientation", "frame_id"):
            if tp.get(f) is None:
                missing.append(f"target_pose.{f}")
    replayable = not (redacted or truncated or missing)
    return {
        "truncated": bool(truncated),
        "redacted": bool(redacted),
        "missing_fields": missing,
        "replayable": bool(replayable),
    }


def _extract_expected_summary(rec: dict[str, Any]) -> dict[str, Any]:
    res_wrap = rec.get("result") or {}
    inner = res_wrap.get("result") or {}
    outputs = inner.get("outputs") or {}
    diag = res_wrap.get("diagnostics") or {}
    ik_c = diag.get("ik_constraints") or {}
    stages = ik_c.get("stages_attempted") or []
    solver_elapsed_s = ik_c.get("elapsed_s")
    if solver_elapsed_s is None and stages:
        solver_elapsed_s = stages[-1].get("elapsed_s")
    alts = outputs.get("alternatives")
    resp_chars = len(json.dumps(res_wrap, ensure_ascii=False))
    return {
        "duration_ms": rec.get("duration_ms"),
        "mcp_success": inner.get("status") == "success" and res_wrap.get("error") is None,
        "status": outputs.get("status"),
        "converged": outputs.get("converged"),
        "iterations": outputs.get("iterations"),
        "position_error_m": outputs.get("position_error_m"),
        "orientation_error_rad": outputs.get("orientation_error_rad"),
        "best_attempt_position_error_m": outputs.get("best_attempt_position_error_m"),
        "best_attempt_orientation_error_rad": outputs.get("best_attempt_orientation_error_rad"),
        "candidate_count": outputs.get("candidate_count"),
        "returned_alternatives_count": len(alts) if isinstance(alts, list) else 0,
        "budget_exhausted": outputs.get("budget_exhausted"),
        "final_damping": outputs.get("final_damping"),
        "seed_status_counts": copy.deepcopy(outputs.get("seed_status_counts") or {}),
        "cache_hit": bool(diag.get("cache_hit", False)),
        "solver_elapsed_s": solver_elapsed_s,
        "failure_reason": ik_c.get("failure_reason"),
        "stage_used": ik_c.get("stage_used"),
        "response_chars": resp_chars,
    }


def build_fixture(trace_path: Path = TRACE_PATH, out_path: Path = OUT_PATH) -> dict[str, Any]:
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    total_mcp_calls = 0
    robot_models: dict[str, dict[str, Any]] = {}
    calls: list[dict[str, Any]] = []

    for line in lines:
        rec = json.loads(line)
        if rec.get("kind") == "mcp_call":
            total_mcp_calls += 1
        args = rec.get("arguments") or {}
        if rec.get("tool") != "execute_skill" or args.get("skill_id") != SKILL_ID:
            continue

        raw_inputs = copy.deepcopy(args.get("inputs") or {})
        completeness = _check_completeness(raw_inputs)
        rm = raw_inputs.pop("robot_model")
        model_id = _canonical_hash(rm)
        if model_id not in robot_models:
            robot_models[model_id] = rm

        tp = raw_inputs.get("target_pose") or {}
        calls.append({
            "seq": rec.get("seq"),
            "timestamp_ms": rec.get("timestamp_ms"),
            "model_id": model_id,
            "joint_names": list(rm.get("joint_names") or []),
            "joint_units": _joint_units(rm),
            "pose_convention": {
                "frame_id": tp.get("frame_id"),
                "position_unit": "m",
                "orientation_convention": "xyzw_unit_quaternion",
            },
            "inputs": raw_inputs,
            "input_completeness": completeness,
            "expected_summary": _extract_expected_summary(rec),
        })

    converged_count = sum(1 for c in calls if c["expected_summary"]["status"] == "CONVERGED")
    timeout_count = sum(1 for c in calls if c["expected_summary"]["status"] == "TIMEOUT")
    truncated_count = sum(1 for c in calls if c["input_completeness"]["truncated"])
    redacted_count = sum(1 for c in calls if c["input_completeness"]["redacted"])
    unreplayable_count = sum(1 for c in calls if not c["input_completeness"]["replayable"])

    fixture = {
        "schema_version": "astra_1226_ik_fixture_v1",
        "source": "RLL-agent/runs/astra_1226_170609_with/trace.jsonl",
        "skill_id": SKILL_ID,
        "task_fingerprint": "a84a8123bff02946",
        "task_seed": 42,
        "solver_random_seed": 7,
        "total_trace_lines": len(lines),
        "total_mcp_calls": total_mcp_calls,
        "total_ik_calls": len(calls),
        "historical_converged": converged_count,
        "historical_timeout": timeout_count,
        "unique_model_count": len(robot_models),
        "audit": {
            "truncated_count": truncated_count,
            "redacted_count": redacted_count,
            "unreplayable_count": unreplayable_count,
        },
        "robot_models": robot_models,
        "calls": calls,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return fixture


def main() -> None:
    fixture = build_fixture()
    print(
        f"Wrote {OUT_PATH}: lines={fixture['total_trace_lines']} "
        f"mcp_calls={fixture['total_mcp_calls']} ik_calls={fixture['total_ik_calls']} "
        f"converged={fixture['historical_converged']} timeout={fixture['historical_timeout']} "
        f"models={fixture['unique_model_count']} audit={fixture['audit']}"
    )


if __name__ == "__main__":
    main()
