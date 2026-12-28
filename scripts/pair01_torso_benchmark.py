#!/usr/bin/env python3
"""P1-1 strategy comparison benchmark on pair01_with_lib_pre via SkillService (offline)."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.kinematics.core_3d import _quaternion_error, forward_kinematics_3d
from robot_skill_mcp.codec import decode
from robot_skill_mcp.service import SkillService

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "pair01_s42"
OUT_JSON = REPO_ROOT / "docs" / "pair01_torso_benchmark.json"


def _independent_fk_verify(q: list[float], target_dict: dict, model) -> dict:
    q_arr = np.asarray(q, dtype=float)
    fk = forward_kinematics_3d(q_arr, model)
    t_pos = np.asarray(target_dict["position"], dtype=float)
    t_quat = np.asarray(target_dict["orientation"], dtype=float)
    t_quat = t_quat / np.linalg.norm(t_quat)
    pos_err = float(np.linalg.norm(t_pos - fk.end_effector_pose.position))
    ori_err = float(np.linalg.norm(_quaternion_error(t_quat, fk.end_effector_pose.orientation)))
    within = bool(model.within_limits(q_arr))
    margins = np.minimum(q_arr - model.joint_lower, model.joint_upper - q_arr)
    rad_margins = margins[1:]
    return {
        "fk_pos_err_m": pos_err,
        "fk_ori_err_rad": ori_err,
        "within_limits": within,
        "min_margin_m": float(margins[0]),
        "min_margin_rad": float(np.min(rad_margins)),
    }


def main() -> None:
    case = json.loads((FIXTURE_DIR / "pair01_with_lib_pre.json").read_text(encoding="utf-8"))
    known_11 = json.loads((FIXTURE_DIR / "known_collision_11.json").read_text(encoding="utf-8"))["candidates"]
    base_inp = copy.deepcopy(case["request"]["arguments"]["inputs"])
    start_q = np.asarray(case["start_q"], dtype=float)
    q0_b1, q0_b2 = float(start_q[0]), float(start_q[1])
    model = decode(base_inp["robot_model"], "RobotModel")
    target_dict = base_inp["target_pose"]
    pos_tol = float(base_inp["position_tolerance"])
    ori_tol = float(base_inp["orientation_tolerance"])

    # Known baseline torso range from alternatives.json (11 collision candidates)
    k11_b1 = [c["q"][0] for c in known_11]
    k11_b2 = [c["q"][1] for c in known_11]
    print(f"Known 11 collision ref: b1 in [{min(k11_b1):.4f}, {max(k11_b1):.4f}] m, b2 in [{min(k11_b2):.4f}, {max(k11_b2):.4f}] rad", flush=True)

    torso_ranking = {
        "priority_joints": ["idx01_body_joint1", "idx02_body_joint2"],
        "diversity_joints": ["idx01_body_joint1", "idx02_body_joint2"],
        "diversity_weight": 0.35,
    }

    strategies = [
        ("1_original_legacy", {}),
        ("2_current_seed_alts_legacy", {"include_alternatives": True, "max_solutions": 10}),
        ("3_fixed_torso_7dof", {
            "fixed_joints": {"idx01_body_joint1": q0_b1, "idx02_body_joint2": q0_b2},
            "reference_q": start_q.tolist(),
            "include_alternatives": True,
            "max_solutions": 10,
        }),
        ("4_lift_only_b2_fixed", {
            "fixed_joints": {"idx02_body_joint2": q0_b2},
            "reference_q": start_q.tolist(),
            "include_alternatives": True,
            "max_solutions": 10,
        }),
        ("5_pitch_only_b1_fixed", {
            "fixed_joints": {"idx01_body_joint1": q0_b1},
            "reference_q": start_q.tolist(),
            "candidate_ranking": torso_ranking,
            "include_alternatives": True,
            "max_solutions": 10,
        }),
        ("6_bounded_9dof_tight_infeasible", {
            "joint_bounds": {
                "idx01_body_joint1": {"max_delta": 0.10},
                "idx02_body_joint2": {"delta_min": -0.20, "delta_max": 0.50},
            },
            "reference_q": start_q.tolist(),
            "candidate_ranking": torso_ranking,
            "include_alternatives": True,
            "max_solutions": 10,
        }),
        ("7_bounded_9dof_feasible", {
            "joint_bounds": {
                "idx01_body_joint1": {"max_delta": 0.12},
                "idx02_body_joint2": {"delta_min": -0.20, "delta_max": 0.75},
            },
            "reference_q": start_q.tolist(),
            "candidate_ranking": torso_ranking,
            "include_alternatives": True,
            "max_solutions": 10,
        }),
        ("8_staged_escalation_shared_20s", {
            "reference_q": start_q.tolist(),
            "candidate_ranking": torso_ranking,
            "include_alternatives": True,
            "max_solutions": 10,
            "constraint_stages": [
                {
                    "name": "fixed_torso",
                    "fixed_joints": {"idx01_body_joint1": q0_b1, "idx02_body_joint2": q0_b2},
                    "random_starts": 12,
                    "timeout_s": 3.0,
                },
                {
                    "name": "lift_only",
                    "fixed_joints": {"idx02_body_joint2": q0_b2},
                    "random_starts": 12,
                    "timeout_s": 3.0,
                },
                {
                    "name": "bounded_9dof",
                    "joint_bounds": {
                        "idx01_body_joint1": {"max_delta": 0.12},
                        "idx02_body_joint2": {"delta_min": -0.20, "delta_max": 0.75},
                    },
                    "random_starts": 30,
                    "timeout_s": 7.0,
                },
                {
                    "name": "pitch_only",
                    "fixed_joints": {"idx01_body_joint1": q0_b1},
                    "random_starts": 30,
                    "timeout_s": 7.0,
                },
            ],
        }),
        ("9_unconstrained_9dof_ranked_diverse", {
            "reference_q": start_q.tolist(),
            "candidate_ranking": torso_ranking,
            "include_alternatives": True,
            "max_solutions": 10,
        }),
    ]

    svc = SkillService(execution_mode="offline", enable_pure_cache=False)
    cid = svc.create_context()["context_id"]
    rows = []
    try:
        for name, extra in strategies:
            inp = copy.deepcopy(base_inp)
            inp.update(extra)
            t0 = time.perf_counter()
            resp = svc.execute_skill("common.kinematics.inverse_kinematics_3d", inp, cid)
            elapsed_s = time.perf_counter() - t0
            resp_chars = len(json.dumps(resp, ensure_ascii=False))
            out = resp["result"]["outputs"]
            diag = resp["diagnostics"]
            ik_c = diag.get("ik_constraints") or {}
            q_main = out.get("joint_positions")
            alts = out.get("alternatives") or []

            fk_all_ok = True
            fk_main = None
            all_qs = []
            if q_main is not None:
                fk_main = _independent_fk_verify(q_main, target_dict, model)
                if not (fk_main["within_limits"] and fk_main["fk_pos_err_m"] <= pos_tol and fk_main["fk_ori_err_rad"] <= ori_tol):
                    fk_all_ok = False
                all_qs.append(q_main)
            for alt in alts:
                fk_a = _independent_fk_verify(alt["joint_positions"], target_dict, model)
                if not (fk_a["within_limits"] and fk_a["fk_pos_err_m"] <= pos_tol and fk_a["fk_ori_err_rad"] <= ori_tol):
                    fk_all_ok = False
                all_qs.append(alt["joint_positions"])

            b1_range = [round(min(q[0] for q in all_qs), 4), round(max(q[0] for q in all_qs), 4)] if all_qs else None
            b2_range = [round(min(q[1] for q in all_qs), 4), round(max(q[1] for q in all_qs), 4)] if all_qs else None
            main_db1 = round(float(q_main[0] - q0_b1), 4) if q_main is not None else None
            main_db2 = round(float(q_main[1] - q0_b2), 4) if q_main is not None else None

            row = {
                "strategy": name,
                "status": out["status"],
                "converged": out["converged"],
                "stage_used": ik_c.get("stage_used"),
                "failure_reason": ik_c.get("failure_reason"),
                "candidate_count": out["candidate_count"],
                "returned_alts": len(alts),
                "pos_err_m": out["position_error_m"],
                "ori_err_rad": out["orientation_error_rad"],
                "best_attempt_pos_m": out["best_attempt_position_error_m"],
                "best_attempt_ori_rad": out["best_attempt_orientation_error_rad"],
                "main_db1_m": main_db1,
                "main_db2_rad": main_db2,
                "main_b1_m": round(float(q_main[0]), 4) if q_main is not None else None,
                "main_b2_rad": round(float(q_main[1]), 4) if q_main is not None else None,
                "all_b1_range_m": b1_range,
                "all_b2_range_rad": b2_range,
                "fk_verified_all": fk_all_ok if all_qs else None,
                "fixed_joints_verified": ik_c.get("fixed_joints_verified"),
                "max_fixed_joint_drift": ik_c.get("max_fixed_joint_drift"),
                "min_margin_m": None if fk_main is None else round(fk_main["min_margin_m"], 4),
                "min_margin_rad": None if fk_main is None else round(fk_main["min_margin_rad"], 4),
                "elapsed_s": round(elapsed_s, 3),
                "budget_exhausted": out["budget_exhausted"],
                "response_chars": resp_chars,
                "under_12000_limit": resp_chars <= 12000,
                "main_q": q_main,
                "sample_alternatives": [
                    {
                        "b1_m": round(float(a["joint_positions"][0]), 4),
                        "b2_rad": round(float(a["joint_positions"][1]), 4),
                        "db1_m": round(float(a["joint_positions"][0] - q0_b1), 4),
                        "db2_rad": round(float(a["joint_positions"][1] - q0_b2), 4),
                        "pos_err_m": a["position_error_m"],
                        "ori_err_rad": a["orientation_error_rad"],
                        "joint_positions": a["joint_positions"],
                    }
                    for a in alts[:3]
                ],
            }
            rows.append(row)
            print(
                f"{name:36s} | {row['status']:14s} | stage={str(row['stage_used']):12s} | "
                f"cands={row['candidate_count']:2d} (alts={row['returned_alts']:2d}) | "
                f"db1={str(main_db1):>7s}m db2={str(main_db2):>7s}rad | "
                f"b2_rng={row['all_b2_range_rad']} | fk={row['fk_verified_all']} | "
                f"t={row['elapsed_s']:5.2f}s | chars={resp_chars}",
                flush=True,
            )
    finally:
        svc.close_context(cid)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "case_id": case["case_id"],
        "target_pose": target_dict,
        "tolerances": {"position_m": pos_tol, "orientation_rad": ori_tol},
        "global_timeout_s": base_inp["timeout_s"],
        "start_q": start_q.tolist(),
        "known_11_collision_torso_range": {
            "b1_m": [round(min(k11_b1), 4), round(max(k11_b1), 4)],
            "b2_rad": [round(min(k11_b2), 4), round(max(k11_b2), 4)],
        },
        "results": rows,
        "note": "Collision freedom is NOT evaluated offline; only Agent whole-scene MuJoCo replay can mark a candidate collision-free.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
