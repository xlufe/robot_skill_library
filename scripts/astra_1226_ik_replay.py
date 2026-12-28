#!/usr/bin/env python3
"""Offline MCP replay, independent FK verification, repeated stability & ablation runner.

Replays all 28 common.kinematics.inverse_kinematics_3d calls from
tests/fixtures/astra_1226_170609/ik_28_calls.json using real offline MCP SkillService.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.kinematics.core_3d import forward_kinematics_3d
from robot_skill_mcp.codec import decode
from robot_skill_mcp.service import SkillService

DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "astra_1226_170609" / "ik_28_calls.json"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "astra_1226_ik_replay_report.json"
MAX_MCP_CHARS = 12000


def _detect_cpu_model() -> str:
    if os.path.exists("/proc/cpuinfo"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "unknown"


def _independent_pose_errors(
    q: np.ndarray,
    model,
    target_pose_dict: dict[str, Any],
) -> tuple[float, float]:
    """Compute position error (m) and principal orientation error (rad) via independent FK."""
    fk = forward_kinematics_3d(q, model)
    p_fk = np.asarray(fk.end_effector_pose.position, dtype=float)
    q_fk = np.asarray(fk.end_effector_pose.orientation, dtype=float)
    q_fk = q_fk / float(np.linalg.norm(q_fk))

    p_tgt = np.asarray(target_pose_dict["position"], dtype=float)
    q_tgt = np.asarray(target_pose_dict["orientation"], dtype=float)
    q_tgt = q_tgt / float(np.linalg.norm(q_tgt))

    pos_err = float(np.linalg.norm(p_fk - p_tgt))
    dot = min(1.0, abs(float(np.dot(q_fk, q_tgt))))
    ori_err = float(2.0 * math.acos(dot))
    return pos_err, ori_err


def verify_candidates_independent_fk(
    model_dict: dict[str, Any],
    call_inputs: dict[str, Any],
    outputs: dict[str, Any],
) -> dict[str, Any]:
    """Independently verify primary solution and all alternatives against FK, limits & fixed joints."""
    if outputs.get("status") != "CONVERGED" or outputs.get("joint_positions") is None:
        return {
            "applicable": False,
            "verified": True,
            "candidates_checked": 0,
            "max_pos_err_m": None,
            "max_ori_err_rad": None,
            "max_fixed_drift": 0.0,
            "all_within_limits": True,
            "failures": [],
        }

    model = decode(model_dict, "RobotModel")
    target_pose = call_inputs["target_pose"]
    mode = str(call_inputs.get("mode", "position"))
    pos_tol = float(call_inputs.get("position_tolerance", 1e-3))
    ori_tol = float(call_inputs.get("orientation_tolerance", 1e-3))
    fixed_joints = call_inputs.get("fixed_joints") or {}
    name_to_idx = {n: i for i, n in enumerate(model.joint_names)}

    candidates: list[tuple[str, Any]] = [("primary", outputs["joint_positions"])]
    for idx, alt in enumerate(outputs.get("alternatives") or []):
        candidates.append((f"alt_{idx}", alt.get("joint_positions")))

    failures: list[str] = []
    max_pos = 0.0
    max_ori = 0.0
    max_drift = 0.0
    all_within_limits = True

    for label, raw_q in candidates:
        q = np.asarray(raw_q, dtype=float)
        if q.shape != (model.dof,) or not np.all(np.isfinite(q)):
            failures.append(f"{label}: invalid vector shape/finiteness")
            continue
        pos_err, ori_err = _independent_pose_errors(q, model, target_pose)
        max_pos = max(max_pos, pos_err)
        max_ori = max(max_ori, ori_err)
        if pos_err > pos_tol + 1e-9:
            failures.append(f"{label}: pos_err={pos_err:.6g} > tol={pos_tol}")
        if mode == "full_pose" and ori_err > ori_tol + 1e-9:
            failures.append(f"{label}: ori_err={ori_err:.6g} > tol={ori_tol}")
        for i in range(model.dof):
            lo = float(model.joint_lower[i])
            hi = float(model.joint_upper[i])
            if q[i] < lo - 1e-9 or q[i] > hi + 1e-9:
                all_within_limits = False
                failures.append(f"{label}: joint {model.joint_names[i]}={q[i]:.6g} out of [{lo}, {hi}]")
        for jname, fval in fixed_joints.items():
            drift = abs(float(q[name_to_idx[jname]]) - float(fval))
            max_drift = max(max_drift, drift)
            if drift > 1e-12:
                failures.append(f"{label}: fixed joint {jname} drift={drift:.3e} > 1e-12")

    return {
        "applicable": True,
        "verified": len(failures) == 0,
        "candidates_checked": len(candidates),
        "max_pos_err_m": round(max_pos, 9),
        "max_ori_err_rad": round(max_ori, 9),
        "max_fixed_drift": float(max_drift),
        "all_within_limits": bool(all_within_limits),
        "failures": failures,
    }


def _mcp_call(
    service: SkillService,
    ctx_id: str,
    model_dict: dict[str, Any],
    raw_inputs: dict[str, Any],
) -> tuple[dict[str, Any], float, int]:
    inputs = copy.deepcopy(raw_inputs)
    inputs["robot_model"] = copy.deepcopy(model_dict)
    t0 = time.perf_counter()
    resp = service.execute_skill(
        "common.kinematics.inverse_kinematics_3d",
        inputs,
        ctx_id,
    )
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    resp_chars = len(json.dumps(resp, ensure_ascii=False))
    return resp, e2e_ms, resp_chars


def _summarize_after(
    resp: dict[str, Any],
    e2e_ms: float,
    resp_chars: int,
    fk_ver: dict[str, Any],
) -> dict[str, Any]:
    inner = resp.get("result") or {}
    outputs = inner.get("outputs") or {}
    diag = resp.get("diagnostics") or {}
    ik_diag = diag.get("ik_diagnostics") or {}
    ik_c = diag.get("ik_constraints") or {}
    alts = outputs.get("alternatives")
    return {
        "mcp_success": inner.get("status") == "success" and resp.get("error") is None,
        "e2e_ms": round(e2e_ms, 2),
        "solver_elapsed_s": ik_c.get("elapsed_s"),
        "status": outputs.get("status"),
        "converged": outputs.get("converged"),
        "iterations": outputs.get("iterations"),
        "iterations_meaning": ik_diag.get("iterations_meaning"),
        "seeds_planned": ik_diag.get("seeds_planned"),
        "seeds_started": ik_diag.get("seeds_started"),
        "position_error_m": outputs.get("position_error_m"),
        "orientation_error_rad": outputs.get("orientation_error_rad"),
        "best_attempt_position_error_m": outputs.get("best_attempt_position_error_m"),
        "best_attempt_orientation_error_rad": outputs.get("best_attempt_orientation_error_rad"),
        "candidate_count": outputs.get("candidate_count"),
        "returned_alternatives_count": len(alts) if isinstance(alts, list) else 0,
        "budget_exhausted": outputs.get("budget_exhausted"),
        "final_damping": outputs.get("final_damping"),
        "seed_status_counts": outputs.get("seed_status_counts") or {},
        "cache_hit": bool(diag.get("cache_hit", False)),
        "failure_reason": ik_c.get("failure_reason"),
        "missing_residual_reason": ik_diag.get("missing_residual_reason"),
        "best_attempt_diagnostic_only": ik_diag.get("best_attempt_diagnostic_only"),
        "stage_used": ik_c.get("stage_used"),
        "response_chars": resp_chars,
        "fk_verification": fk_ver,
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _timeout_cause_for_call(after: dict[str, Any], inputs: dict[str, Any]) -> str | None:
    if after["status"] != "TIMEOUT":
        return None
    if inputs.get("fixed_joints"):
        return "normal_budget_exhaustion_infeasible_under_fixed_joints"
    return "normal_budget_exhaustion"


def run_replay(fixture_path: Path = DEFAULT_FIXTURE, output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    models = fixture["robot_models"]
    calls = fixture["calls"]

    service = SkillService(execution_mode="offline")

    # 1. Sequential session replay (1 shared context matching trace order & pure-cache behavior)
    ctx_seq = service.create_context()["context_id"]
    per_call: list[dict[str, Any]] = []
    by_seq: dict[int, dict[str, Any]] = {}
    regressions: list[int] = []
    unreproducible: list[int] = []

    try:
        for call in calls:
            seq = int(call["seq"])
            model_dict = models[call["model_id"]]
            raw_inputs = call["inputs"]
            resp, e2e_ms, resp_chars = _mcp_call(service, ctx_seq, model_dict, raw_inputs)
            outputs = (resp.get("result") or {}).get("outputs") or {}
            fk_ver = verify_candidates_independent_fk(model_dict, raw_inputs, outputs)
            after = _summarize_after(resp, e2e_ms, resp_chars, fk_ver)
            before = call["expected_summary"]
            status_match = (before["status"] == after["status"])
            if not status_match:
                unreproducible.append(seq)
            if before["status"] == "CONVERGED" and after["status"] != "CONVERGED":
                regressions.append(seq)

            entry = {
                "seq": seq,
                "model_id": call["model_id"],
                "fixed_joints": raw_inputs.get("fixed_joints") or {},
                "timeout_s": raw_inputs.get("timeout_s"),
                "random_starts": raw_inputs.get("random_starts"),
                "status_match": status_match,
                "timeout_cause": _timeout_cause_for_call(after, raw_inputs),
                "before": before,
                "after": after,
            }
            per_call.append(entry)
            by_seq[seq] = call
    finally:
        service.close_context(ctx_seq)

    # 2. Repeated stability benchmark (>= 3 cold runs + warm cached check per target seq)
    repeat_seqs = [64, 77, 62, 75, 59, 72]
    repeated_benchmarks: dict[str, Any] = {}
    for seq in repeat_seqs:
        call = by_seq[seq]
        model_dict = models[call["model_id"]]
        raw_inputs = call["inputs"]
        cold_runs: list[dict[str, Any]] = []
        warm_run: dict[str, Any] | None = None

        for run_idx in range(1, 4):
            cid = service.create_context()["context_id"]
            try:
                resp, e2e_ms, resp_chars = _mcp_call(service, cid, model_dict, raw_inputs)
                outputs = (resp.get("result") or {}).get("outputs") or {}
                fk_ver = verify_candidates_independent_fk(model_dict, raw_inputs, outputs)
                summary = _summarize_after(resp, e2e_ms, resp_chars, fk_ver)
                summary["run"] = run_idx
                summary["cold_or_warm"] = "cold"
                cold_runs.append(summary)

                if run_idx == 1:
                    w_resp, w_e2e_ms, w_chars = _mcp_call(service, cid, model_dict, raw_inputs)
                    w_out = (w_resp.get("result") or {}).get("outputs") or {}
                    w_fk = verify_candidates_independent_fk(model_dict, raw_inputs, w_out)
                    warm_run = _summarize_after(w_resp, w_e2e_ms, w_chars, w_fk)
                    warm_run["cold_or_warm"] = "warm_same_context_repeat"
            finally:
                service.close_context(cid)

        cold_times = [r["e2e_ms"] for r in cold_runs]
        repeated_benchmarks[str(seq)] = {
            "seq": seq,
            "historical_status": call["expected_summary"]["status"],
            "fixed_joints": raw_inputs.get("fixed_joints") or {},
            "cold_runs": cold_runs,
            "cold_e2e_ms_min": round(min(cold_times), 2),
            "cold_e2e_ms_median": round(statistics.median(cold_times), 2),
            "cold_e2e_ms_max": round(max(cold_times), 2),
            "statuses": [r["status"] for r in cold_runs],
            "warm_repeat_on_same_context": warm_run,
        }

    # 3. Single-factor diagnostic ablations on seq 64 (baseline unchanged)
    call64 = by_seq[64]
    model64 = models[call64["model_id"]]
    base_in64 = call64["inputs"]

    ablation_specs = [
        ("baseline_original", {}),
        ("ablation_max_iterations_100", {"max_iterations": 100}),
        ("ablation_random_starts_5", {"random_starts": 5}),
        ("ablation_no_timeout_22_seeds", {"timeout_s": None}),
        ("ablation_remove_fixed_joints_diag_only", {"_remove_fixed_joints": True}),
    ]
    ablations: list[dict[str, Any]] = []
    for name, overrides in ablation_specs:
        mod_in = copy.deepcopy(base_in64)
        remove_fix = overrides.get("_remove_fixed_joints", False)
        for k, v in overrides.items():
            if k == "_remove_fixed_joints":
                continue
            if v is None:
                mod_in.pop(k, None)
            else:
                mod_in[k] = v
        if remove_fix:
            mod_in.pop("fixed_joints", None)
        cid = service.create_context()["context_id"]
        try:
            resp, e2e_ms, resp_chars = _mcp_call(service, cid, model64, mod_in)
            outputs = (resp.get("result") or {}).get("outputs") or {}
            fk_ver = verify_candidates_independent_fk(model64, mod_in, outputs)
            row = _summarize_after(resp, e2e_ms, resp_chars, fk_ver)
            row["experiment"] = name
            if outputs.get("joint_positions") is not None:
                pitch_idx = call64["joint_names"].index("idx02_body_joint2")
                row["solution_idx02_body_joint2_rad"] = round(float(outputs["joint_positions"][pitch_idx]), 6)
            ablations.append(row)
        finally:
            service.close_context(cid)

    before_ms = [float(c["before"]["duration_ms"]) for c in per_call]
    after_ms = [float(c["after"]["e2e_ms"]) for c in per_call]
    after_nocache_ms = [float(c["after"]["e2e_ms"]) for c in per_call if not c["after"]["cache_hit"]]

    summary = {
        "total_calls": len(per_call),
        "before_converged": sum(1 for c in per_call if c["before"]["status"] == "CONVERGED"),
        "before_timeout": sum(1 for c in per_call if c["before"]["status"] == "TIMEOUT"),
        "after_converged": sum(1 for c in per_call if c["after"]["status"] == "CONVERGED"),
        "after_timeout": sum(1 for c in per_call if c["after"]["status"] == "TIMEOUT"),
        "historical_timeout_reproduced": all(
            c["after"]["status"] == "TIMEOUT" for c in per_call if c["seq"] in (64, 77)
        ),
        "unreproducible_seqs": unreproducible,
        "unreproducible_count": len(unreproducible),
        "regressed_seqs": regressions,
        "regression_count": len(regressions),
        "before_median_ms": round(statistics.median(before_ms), 2),
        "before_p95_ms": round(_percentile(before_ms, 95.0) or 0.0, 2),
        "after_median_ms": round(statistics.median(after_ms), 2),
        "after_p95_ms": round(_percentile(after_ms, 95.0) or 0.0, 2),
        "after_nocache_median_ms": round(statistics.median(after_nocache_ms), 2),
        "after_nocache_p95_ms": round(_percentile(after_nocache_ms, 95.0) or 0.0, 2),
        "all_fk_verified": all(c["after"]["fk_verification"]["verified"] for c in per_call),
        "max_response_chars": max(c["after"]["response_chars"] for c in per_call),
        "all_within_mcp_12k_limit": all(c["after"]["response_chars"] <= MAX_MCP_CHARS for c in per_call),
    }

    report = {
        "report_version": "astra_1226_ik_replay_v1",
        "environment": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_model": _detect_cpu_model(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "execution_mode": "offline",
            "task_fingerprint": fixture["task_fingerprint"],
            "task_seed": fixture["task_seed"],
            "solver_random_seed": fixture["solver_random_seed"],
        },
        "summary": summary,
        "per_call_28": per_call,
        "repeated_benchmarks": repeated_benchmarks,
        "single_factor_ablations_seq64": ablations,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay 28 astra_1226 IK calls via offline MCP.")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_replay(args.fixture, args.output)
    s = report["summary"]
    print(
        f"Replay complete -> {args.output}\n"
        f"  before: {s['before_converged']}/{s['total_calls']} CONVERGED, "
        f"median={s['before_median_ms']}ms, p95={s['before_p95_ms']}ms\n"
        f"  after : {s['after_converged']}/{s['total_calls']} CONVERGED, "
        f"median={s['after_median_ms']}ms, p95={s['after_p95_ms']}ms\n"
        f"  timeout_reproduced={s['historical_timeout_reproduced']} "
        f"unreproducible={s['unreproducible_count']} regressions={s['regression_count']} "
        f"fk_verified={s['all_fk_verified']} max_chars={s['max_response_chars']}"
    )


if __name__ == "__main__":
    main()
