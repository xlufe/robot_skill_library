"""Execution diagnostics separating MCP call outcome, numerical convergence,
modeled-joint static limits, whole-body dynamic safety, and task completion.

All fields emitted here are additive MCP-layer diagnostics: they do not modify
core skill output schemas (e.g., V9.2 31-key IK outputs) or claim physical
execution safety when whole-body state or dynamics models are absent.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core import JointType, RobotModel, SkillResult

KINEMATICS_3D_SKILLS = frozenset({
    "common.kinematics.forward_kinematics_3d",
    "common.kinematics.inverse_kinematics_3d",
    "common.kinematics.compute_jacobian_6d",
    "common.kinematics.check_reachability_3d",
})

KINEMATICS_PLANAR_SKILLS = frozenset({
    "common.kinematics.forward_kinematics",
    "common.kinematics.inverse_kinematics",
    "common.kinematics.compute_jacobian",
    "common.kinematics.check_reachability",
})

LIMIT_CHECK_SKILLS = frozenset({
    "common.kinematics.check_joint_limits",
})

IK_SKILLS = frozenset({
    "common.kinematics.inverse_kinematics_3d",
    "common.kinematics.inverse_kinematics",
    "planning.solve_constrained_ik",
})

UNREACHABLE_STATUSES = frozenset({"GEOMETRICALLY_UNREACHABLE", "unreachable"})
NOT_CONVERGED_STATUSES = frozenset({"TIMEOUT", "MAX_ITERATIONS", "SINGULAR_STALL", "timeout"})
CONVERGED_STATUSES = frozenset({"CONVERGED", "ok"})

# Conservative near-limit warning thresholds by physical unit.
NEAR_LIMIT_RAD = 0.05
NEAR_LIMIT_M = 0.01


def classify_failure_category(result: SkillResult) -> str:
    """Map a failed SkillResult into one of the 6 explicit failure categories."""
    if result.error_type == "SkillNotFoundError":
        return "unknown_skill"
    if result.error_code == "UNSUPPORTED_OPERATION" or result.error_type in (
        "BackendUnavailable",
        "UnsupportedOperationError",
        "PreconditionError",
    ):
        return "offline_unsupported"
    if result.error_code == "UNREACHABLE" or result.error_type == "UnreachableError":
        return "unreachable"
    if result.error_code == "NUMERICAL_FAILURE" or result.error_type == "NumericalFailureError":
        return "not_converged"
    if result.error_code in ("VALIDATION_ERROR", "OUT_OF_RANGE") or result.error_type in (
        "ValidationError",
        "OutOfRangeError",
        "ConfigurationError",
    ):
        return "input_error"
    return "backend_error"


def _joint_units(model: RobotModel) -> list[str]:
    if model.kinematics_type == "serial_chain" and model.joints:
        return ["m" if j.joint_type == JointType.PRISMATIC else "rad" for j in model.joints]
    return ["rad"] * model.dof


def _joint_types(model: RobotModel) -> list[str]:
    if model.kinematics_type == "serial_chain" and model.joints:
        return [j.joint_type.value for j in model.joints]
    return ["revolute"] * model.dof


def compute_joint_limit_margins(
    q_values: Any,
    model: RobotModel,
    *,
    evaluated_on: str,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Compute per-joint and minimum static hard-limit margins for modeled joints."""
    q = np.asarray(q_values, dtype=float)
    lower = np.asarray(model.joint_lower, dtype=float)
    upper = np.asarray(model.joint_upper, dtype=float)
    names = list(model.joint_names or [f"joint_{i}" for i in range(model.dof)])
    units = _joint_units(model)

    per_joint: list[dict[str, Any]] = []
    near_limit: list[dict[str, Any]] = []
    min_by_unit: dict[str, dict[str, Any]] = {}
    within_all = True

    min_overall_val: float | None = None
    min_overall_joint: str | None = None
    min_overall_unit: str | None = None

    for i in range(model.dof):
        val = float(q[i])
        lo = float(lower[i])
        hi = float(upper[i])
        lo_m = val - lo
        hi_m = hi - val
        margin = float(min(lo_m, hi_m))
        unit = units[i]
        within = bool(margin >= -tolerance)
        if not within:
            within_all = False

        entry = {
            "joint": names[i],
            "unit": unit,
            "value": val,
            "lower": lo,
            "upper": hi,
            "lower_margin": lo_m,
            "upper_margin": hi_m,
            "min_margin": margin,
            "within_limits": within,
        }
        per_joint.append(entry)

        threshold = NEAR_LIMIT_M if unit == "m" else NEAR_LIMIT_RAD
        if margin < threshold:
            near_limit.append({
                "joint": names[i],
                "unit": unit,
                "min_margin": margin,
                "bound": "lower" if lo_m <= hi_m else "upper",
            })

        if unit not in min_by_unit or margin < min_by_unit[unit]["value"]:
            min_by_unit[unit] = {"value": margin, "joint": names[i], "unit": unit}

        if min_overall_val is None or margin < min_overall_val:
            min_overall_val = margin
            min_overall_joint = names[i]
            min_overall_unit = unit

    return {
        "evaluated_on": evaluated_on,
        "within_limits": within_all,
        "min_margin": min_overall_val,
        "min_margin_joint": min_overall_joint,
        "min_margin_unit": min_overall_unit,
        "min_margin_by_unit": min_by_unit,
        "near_limit_joints": near_limit,
    }


def _detect_implicit_defaults(skill_id: str, raw_inputs: dict[str, Any]) -> list[str]:
    defaults: list[str] = []
    rm = raw_inputs.get("robot_model")
    if isinstance(rm, dict):
        if not rm.get("base_frame"):
            defaults.append("robot_model.base_frame (omitted; defaulted to 'base')")
        if not rm.get("end_effector_frame"):
            defaults.append("robot_model.end_effector_frame (omitted; defaulted to 'ee')")
        if rm.get("capabilities") is None:
            defaults.append("robot_model.capabilities (omitted)")
        if rm.get("max_velocity") is None:
            defaults.append("robot_model.max_velocity (omitted; joint velocity limits not evaluated)")
    tp = raw_inputs.get("target_pose")
    if isinstance(tp, dict):
        if not tp.get("frame_id"):
            defaults.append("target_pose.frame_id (omitted)")
    if skill_id == "common.kinematics.inverse_kinematics_3d" and raw_inputs.get("seed_q") is None:
        defaults.append("inputs.seed_q (omitted; home_configuration + RNG starts used)")
    return defaults


def build_execution_diagnostics(
    *,
    skill_id: str,
    meta: Any | None,
    raw_inputs: dict[str, Any],
    decoded_args: dict[str, Any] | None,
    result: SkillResult,
    context_model: RobotModel | None,
    execution_mode: str,
    cache_hit: bool = False,
    ik_constraint_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured, backward-compatible diagnostics for an execute_skill response."""
    mcp_succeeded = bool(result.success)
    outputs = result.outputs if isinstance(result.outputs, dict) else {}

    # 1. Determine outcome_category and numerical_converged
    numerical_converged: bool | None = None
    if not mcp_succeeded:
        outcome_category = classify_failure_category(result)
        if skill_id in IK_SKILLS:
            numerical_converged = False
    elif skill_id in IK_SKILLS:
        ik_status = outputs.get("status")
        if ik_status in CONVERGED_STATUSES and outputs.get("converged") is True:
            outcome_category = "converged"
            numerical_converged = True
        elif ik_status in UNREACHABLE_STATUSES:
            outcome_category = "unreachable"
            numerical_converged = False
        elif ik_status in NOT_CONVERGED_STATUSES:
            outcome_category = "not_converged"
            numerical_converged = False
        else:
            outcome_category = "not_converged"
            numerical_converged = bool(outputs.get("converged"))
    elif skill_id == "common.kinematics.check_reachability_3d":
        pos_s = outputs.get("position_ik_status")
        pose_s = outputs.get("pose_ik_status")
        if outputs.get("position_reachable") is False and outputs.get("pose_reachable") is False:
            outcome_category = "unreachable"
            numerical_converged = False
        elif outputs.get("position_reachable") is True or outputs.get("pose_reachable") is True:
            outcome_category = "converged"
            numerical_converged = True
        elif pos_s in NOT_CONVERGED_STATUSES or pose_s in NOT_CONVERGED_STATUSES:
            outcome_category = "not_converged"
            numerical_converged = False
        else:
            outcome_category = "completed"
    elif skill_id == "common.kinematics.check_reachability":
        st = outputs.get("status")
        if st in CONVERGED_STATUSES and outputs.get("reachable") is True:
            outcome_category = "converged"
            numerical_converged = True
        elif st in UNREACHABLE_STATUSES:
            outcome_category = "unreachable"
            numerical_converged = False
        else:
            outcome_category = "not_converged"
            numerical_converged = False
    else:
        outcome_category = "completed"

    # 2. Resolve effective RobotModel (explicit input takes precedence over context model)
    effective_model: RobotModel | None = None
    if isinstance(decoded_args, dict) and isinstance(decoded_args.get("robot_model"), RobotModel):
        effective_model = decoded_args["robot_model"]
    elif context_model is not None and (
        skill_id in KINEMATICS_3D_SKILLS
        or skill_id in KINEMATICS_PLANAR_SKILLS
        or skill_id in LIMIT_CHECK_SKILLS
        or skill_id == "planning.solve_constrained_ik"
    ):
        effective_model = context_model

    # 3. Compute 5-layer status and scope/margin diagnostics
    controlled_limits_status = "not_evaluated"
    joint_limit_margins: dict[str, Any] | None = None
    model_coverage: dict[str, Any] | None = None
    checked_items: list[str] = []
    unchecked_items: list[str] = []
    input_limitations: list[str] = []

    is_kinematics = (
        skill_id in KINEMATICS_3D_SKILLS
        or skill_id in KINEMATICS_PLANAR_SKILLS
        or skill_id in LIMIT_CHECK_SKILLS
        or skill_id == "planning.solve_constrained_ik"
    )

    if effective_model is not None and is_kinematics:
        raw_rm = raw_inputs.get("robot_model") if isinstance(raw_inputs.get("robot_model"), dict) else {}
        model_coverage = {
            "model_name": effective_model.name,
            "kinematics_type": effective_model.kinematics_type,
            "dof": int(effective_model.dof),
            "modeled_joint_names": list(effective_model.joint_names),
            "modeled_joint_types": _joint_types(effective_model),
            "modeled_joint_units": _joint_units(effective_model),
            "base_frame": effective_model.base_frame,
            "base_frame_explicit": bool(raw_rm.get("base_frame")) if raw_rm else False,
            "end_effector_frame": effective_model.end_effector_frame,
            "end_effector_frame_explicit": bool(raw_rm.get("end_effector_frame")) if raw_rm else False,
            "whole_body_state_provided": False,
            "dynamics_model_provided": False,
        }

        if mcp_succeeded and skill_id in IK_SKILLS:
            mode = (decoded_args or {}).get("mode", "position") if skill_id == "common.kinematics.inverse_kinematics_3d" else "position"
            checked_items.append("modeled_chain_fk_position_error")
            if mode == "full_pose":
                checked_items.append("modeled_chain_fk_orientation_error")
            if numerical_converged and outputs.get("joint_positions") is not None:
                joint_limit_margins = compute_joint_limit_margins(
                    outputs["joint_positions"], effective_model, evaluated_on="solution"
                )
                controlled_limits_status = (
                    "satisfied" if joint_limit_margins["within_limits"] else "violated"
                )
                checked_items.append("modeled_joints_static_hard_limits")
            elif outputs.get("best_attempt_joint_positions") is not None:
                joint_limit_margins = compute_joint_limit_margins(
                    outputs["best_attempt_joint_positions"],
                    effective_model,
                    evaluated_on="best_attempt_not_converged",
                )
                controlled_limits_status = "not_evaluated"
        elif mcp_succeeded and skill_id in LIMIT_CHECK_SKILLS:
            checked_items.append("modeled_joints_static_hard_limits")
            q_in = (decoded_args or {}).get("joint_positions")
            if q_in is not None:
                tol = float((decoded_args or {}).get("tolerance", 1e-9))
                joint_limit_margins = compute_joint_limit_margins(
                    q_in, effective_model, evaluated_on="input_joint_positions", tolerance=tol
                )
            controlled_limits_status = "satisfied" if outputs.get("within_limits") else "violated"
        elif mcp_succeeded and skill_id in (
            "common.kinematics.forward_kinematics_3d",
            "common.kinematics.forward_kinematics",
            "common.kinematics.compute_jacobian_6d",
            "common.kinematics.compute_jacobian",
        ):
            checked_items.append("modeled_chain_kinematics_only")

        unchecked_items = [
            "unmodeled_joints",
            "whole_body_kinematic_coupling",
            "whole_body_dynamic_safety",
            "self_collision_and_environment_collision",
            "trajectory_continuity_and_execution_duration",
            "physical_task_completion",
        ]
        input_limitations = [
            "Bare numeric joint vectors (e.g., seed_q / joint_positions without joint names) cannot detect permuted joint ordering; values are interpreted strictly in robot_model.joint_names order.",
        ]
    elif mcp_succeeded and meta is not None:
        impl = getattr(meta.implementation_type, "value", str(meta.implementation_type))
        if impl == "controller":
            checked_items.append("adapter_execution_and_post_state_verification")
            unchecked_items.append("whole_body_dynamic_safety (unless evaluated by external runtime)")
        else:
            checked_items.append("offline_computation_or_rule_evaluation")
            unchecked_items.append("physical_robot_state_and_task_completion")

    status_layers = {
        "mcp_call_succeeded": mcp_succeeded,
        "numerical_converged": numerical_converged,
        "controlled_joints_static_limits": controlled_limits_status,
        "whole_body_dynamic_safety": "not_evaluated",
        "task_completed": "not_evaluated",
        "execution_authorized": False,
    }

    safety_notice = (
        "Offline computation/check result only: does NOT evaluate whole-body dynamic safety, "
        "unmodeled joints, collision, or physical task completion, and does NOT authorize direct execution."
        if execution_mode == "offline" or is_kinematics
        else "Simulation/mock adapter result only; not verified on real hardware."
    )

    diag = {
        "execution_mode": execution_mode,
        "outcome_category": outcome_category,
        "cache_hit": bool(cache_hit),
        "status_layers": status_layers,
        "model_coverage": model_coverage,
        "checked_items": checked_items,
        "unchecked_items": unchecked_items,
        "joint_limit_margins": joint_limit_margins,
        "implicit_defaults_used": _detect_implicit_defaults(skill_id, raw_inputs),
        "input_limitations": input_limitations,
        "safety_notice": safety_notice,
    }
    if ik_constraint_report is not None:
        alts = outputs.get("alternatives") if isinstance(outputs, dict) else []
        diag["ik_constraints"] = {
            **ik_constraint_report,
            "returned_alternatives_count": len(alts) if isinstance(alts, list) else 0,
            "collision_checked": "not_evaluated",
        }
    if skill_id in IK_SKILLS:
        rep = ik_constraint_report if isinstance(ik_constraint_report, dict) else {}
        executable_solution = bool(
            mcp_succeeded and numerical_converged and outputs.get("joint_positions") is not None
        )
        if executable_solution:
            missing_residual_reason = None
        elif not mcp_succeeded:
            missing_residual_reason = f"mcp_call_failed:{outcome_category}"
        elif rep.get("missing_residual_reason"):
            missing_residual_reason = rep["missing_residual_reason"]
        else:
            st = outputs.get("status")
            if st in UNREACHABLE_STATUSES:
                missing_residual_reason = "geometrically_unreachable"
            elif st in ("TIMEOUT", "timeout") or outputs.get("budget_exhausted"):
                missing_residual_reason = "timeout_no_converged_solution"
            else:
                missing_residual_reason = "numerical_not_converged"

        seed_counts = outputs.get("seed_status_counts")
        fallback_started = (
            int(sum(int(v) for v in seed_counts.values()))
            if isinstance(seed_counts, dict) else 0
        )
        fallback_iter_meaning = (
            "selected_solution_seed_iteration"
            if executable_solution
            else (
                "selected_best_attempt_seed_iteration"
                if (mcp_succeeded and outputs.get("best_attempt_joint_positions") is not None)
                else "not_evaluated"
            )
        )
        diag["ik_diagnostics"] = {
            "executable_solution_available": executable_solution,
            "missing_residual_reason": missing_residual_reason,
            "best_attempt_diagnostic_only": bool(
                mcp_succeeded
                and not numerical_converged
                and outputs.get("best_attempt_joint_positions") is not None
            ),
            "iterations_meaning": rep.get("iterations_meaning", fallback_iter_meaning),
            "seeds_planned": rep.get("seeds_planned"),
            "seeds_started": rep.get("seeds_started", fallback_started if mcp_succeeded else 0),
            "converged_candidates_preserved": int(outputs.get("candidate_count") or 0) if mcp_succeeded else 0,
            "budget_exhausted": bool(outputs.get("budget_exhausted", False)) if mcp_succeeded else False,
            "solver_random_seed": 7 if skill_id == "common.kinematics.inverse_kinematics_3d" else None,
        }
    return diag


def compact_diagnostics_for_budget(
    response: dict[str, Any],
    *,
    max_chars: int = 11500,
) -> dict[str, Any]:
    """Keep serialized MCP response under max_chars without ever truncating candidate joint vectors."""
    import json

    if len(json.dumps(response, ensure_ascii=False)) <= max_chars:
        return response
    diag = response.get("diagnostics")
    if not isinstance(diag, dict):
        return response
    # Step 1: drop verbose prose fields first while preserving all joint vectors & structured counts
    for key in ("safety_notice", "input_limitations", "implicit_defaults_used"):
        if key in diag:
            diag[key] = [] if isinstance(diag[key], list) else ""
    diag["diagnostics_compacted"] = True
    if len(json.dumps(response, ensure_ascii=False)) <= max_chars:
        return response
    # Step 2: compact stage history details while preserving stage_used, failure_reason, and all joint vectors
    ik_c = diag.get("ik_constraints")
    if isinstance(ik_c, dict) and isinstance(ik_c.get("stages_attempted"), list):
        ik_c["stages_attempted"] = [
            {
                "name": s.get("name"),
                "status": s.get("status"),
                "converged": s.get("converged"),
                "candidate_count": s.get("candidate_count"),
                "failure_reason": s.get("failure_reason"),
            }
            for s in ik_c["stages_attempted"]
        ]
    return response
