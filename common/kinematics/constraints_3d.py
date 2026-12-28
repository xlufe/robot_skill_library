"""common.kinematics.constraints_3d — Graded joint constraints, staged relaxation,
and normalized mixed-unit candidate ranking for 3D serial-chain IK.

Design principles:
- Strictly model-driven by ``robot_model.joint_names`` and ``JointType``; zero
  hardcoded robot names, joint indices, or task answers.
- Hard constraints (``fixed_joints``, ``joint_bounds``, ``constraint_stages``)
  are never silently relaxed; every stage shares one global ``timeout_s``.
- Mixed physical units (prismatic ``m`` vs revolute ``rad``) are always
  normalized by range or caller-supplied positive scales before combining.
- Ranking and diversity selection operate ONLY on valid candidates that satisfy
  pose tolerances, mechanical hard limits, and active stage hard constraints.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from core import JointType, Pose, RobotModel, ValidationError
from .._validation import as_vector

LIMIT_TOL = 1e-9
FIXED_TOL = 1e-15

ALLOWED_BOUND_SPEC_KEYS = frozenset({"min", "max", "max_delta", "delta_min", "delta_max"})
ALLOWED_STAGE_KEYS = frozenset({
    "name",
    "fixed_joints",
    "joint_bounds",
    "random_starts",
    "max_iterations",
    "timeout_s",
    "stop_on_converged",
})
ALLOWED_RANKING_KEYS = frozenset({
    "priority_joints",
    "diversity_joints",
    "displacement_scales",
    "weights",
    "diversity_weight",
})
ALLOWED_WEIGHT_KEYS = frozenset({
    "priority_displacement",
    "continuity",
    "limit_margin",
    "pose_error",
})

DEFAULT_RANKING_WEIGHTS: dict[str, float] = {
    "priority_displacement": 0.45,
    "continuity": 0.25,
    "limit_margin": 0.20,
    "pose_error": 0.10,
}
DEFAULT_DIVERSITY_WEIGHT = 0.35


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationError(f"{name} 必须为有限数值", field=name, actual=type(value).__name__)
    out = float(value)
    if not math.isfinite(out):
        raise ValidationError(f"{name} 必须为有限数值（拒绝 NaN/Inf）", field=name)
    return out


def _joint_units(model: RobotModel) -> list[str]:
    return ["m" if j.joint_type == JointType.PRISMATIC else "rad" for j in model.joints]


def resolve_reference_q(
    reference_q: Any,
    seed_q: Any,
    model: RobotModel,
) -> tuple[np.ndarray | None, str]:
    """Validate and resolve reference joint configuration in ``model.joint_names`` order."""
    if reference_q is not None:
        if isinstance(reference_q, dict):
            names = list(model.joint_names)
            unknown = sorted(set(reference_q) - set(names))
            missing = sorted(set(names) - set(reference_q))
            if unknown or missing:
                raise ValidationError(
                    "reference_q 字典键必须与 robot_model.joint_names 完全一致",
                    unknown_joints=unknown,
                    missing_joints=missing,
                    allowed_joints=names,
                )
            vec = np.array([_finite_number(reference_q[n], f"reference_q.{n}") for n in names], dtype=float)
            return vec, "reference_q"
        return as_vector(reference_q, "reference_q", length=model.dof), "reference_q"
    if seed_q is not None:
        return as_vector(seed_q, "seed_q", length=model.dof), "seed_q"
    return None, "none"


def _validate_fixed_joints(
    fixed_joints: Any,
    model: RobotModel,
    *,
    field_prefix: str = "fixed_joints",
) -> dict[str, float]:
    if fixed_joints is None:
        return {}
    if not isinstance(fixed_joints, dict):
        raise ValidationError(f"{field_prefix} 必须为关节名到数值的映射", field=field_prefix)
    name_to_idx = {name: i for i, name in enumerate(model.joint_names)}
    units = _joint_units(model)
    unknown = sorted(k for k in fixed_joints if k not in name_to_idx)
    if unknown:
        raise ValidationError(
            f"{field_prefix} 包含未知关节名称",
            field=field_prefix,
            unknown_joints=unknown,
            allowed_joints=list(model.joint_names),
        )
    resolved: dict[str, float] = {}
    for name, raw_val in fixed_joints.items():
        val = _finite_number(raw_val, f"{field_prefix}.{name}")
        idx = name_to_idx[name]
        lo = float(model.joint_lower[idx])
        hi = float(model.joint_upper[idx])
        if val < lo - LIMIT_TOL or val > hi + LIMIT_TOL:
            raise ValidationError(
                f"{field_prefix}.{name} 超出模型硬限位 [{lo}, {hi}] ({units[idx]})",
                field=f"{field_prefix}.{name}",
                joint=name,
                value=val,
                model_lower=lo,
                model_upper=hi,
                unit=units[idx],
                error_code="OUT_OF_RANGE",
            )
        resolved[name] = float(np.clip(val, lo, hi))
    return resolved


def _resolve_single_bound(
    name: str,
    spec: Any,
    idx: int,
    model: RobotModel,
    ref_q: np.ndarray | None,
    field_prefix: str,
) -> tuple[float, float]:
    lo_m = float(model.joint_lower[idx])
    hi_m = float(model.joint_upper[idx])
    unit = _joint_units(model)[idx]
    path = f"{field_prefix}.{name}"

    if isinstance(spec, (list, tuple)):
        if len(spec) != 2:
            raise ValidationError(f"{path} 区间列表必须恰有 2 个元素 [min, max]", field=path)
        req_lo = _finite_number(spec[0], f"{path}[0]")
        req_hi = _finite_number(spec[1], f"{path}[1]")
        if req_lo > req_hi:
            raise ValidationError(
                f"{path} 下界大于上界 ({req_lo} > {req_hi})",
                field=path, min=req_lo, max=req_hi,
            )
    elif isinstance(spec, dict):
        unknown_keys = sorted(set(spec) - ALLOWED_BOUND_SPEC_KEYS)
        if unknown_keys:
            raise ValidationError(
                f"{path} 包含未知区间字段: {unknown_keys}",
                field=path, unknown_keys=unknown_keys,
                allowed_keys=sorted(ALLOWED_BOUND_SPEC_KEYS),
            )
        if not spec:
            raise ValidationError(f"{path} 区间配置不能为空对象", field=path)
        if "max_delta" in spec and ("delta_min" in spec or "delta_max" in spec):
            raise ValidationError(
                f"{path} 不得同时指定 max_delta 与 delta_min/delta_max",
                field=path,
            )
        abs_lo = lo_m if "min" not in spec or spec["min"] is None else _finite_number(spec["min"], f"{path}.min")
        abs_hi = hi_m if "max" not in spec or spec["max"] is None else _finite_number(spec["max"], f"{path}.max")
        if abs_lo > abs_hi:
            raise ValidationError(f"{path} 绝对区间下界大于上界", field=path, min=abs_lo, max=abs_hi)

        rel_lo, rel_hi = -math.inf, math.inf
        has_rel = any(k in spec and spec[k] is not None for k in ("max_delta", "delta_min", "delta_max"))
        if has_rel:
            if ref_q is None:
                raise ValidationError(
                    f"{path} 使用相对约束时必须提供 reference_q 或 seed_q",
                    field=path, joint=name,
                )
            ref_val = float(ref_q[idx])
            if "max_delta" in spec and spec["max_delta"] is not None:
                d = _finite_number(spec["max_delta"], f"{path}.max_delta")
                if d < 0:
                    raise ValidationError(f"{path}.max_delta 必须 >= 0", field=f"{path}.max_delta", value=d)
                rel_lo, rel_hi = ref_val - d, ref_val + d
            else:
                if "delta_min" in spec and spec["delta_min"] is not None:
                    rel_lo = ref_val + _finite_number(spec["delta_min"], f"{path}.delta_min")
                if "delta_max" in spec and spec["delta_max"] is not None:
                    rel_hi = ref_val + _finite_number(spec["delta_max"], f"{path}.delta_max")
                if rel_lo > rel_hi:
                    raise ValidationError(
                        f"{path} 相对区间 delta_min > delta_max",
                        field=path, delta_min=spec.get("delta_min"), delta_max=spec.get("delta_max"),
                    )
        req_lo = max(abs_lo, rel_lo)
        req_hi = min(abs_hi, rel_hi)
        if req_lo > req_hi + LIMIT_TOL:
            raise ValidationError(
                f"{path} 绝对与相对区间交集为空",
                field=path, joint=name, lower=req_lo, upper=req_hi, unit=unit,
            )
    else:
        raise ValidationError(
            f"{path} 必须为 [min, max] 或区间对象 {{min, max, max_delta, delta_min, delta_max}}",
            field=path,
        )

    eff_lo = max(lo_m, req_lo)
    eff_hi = min(hi_m, req_hi)
    if eff_lo > eff_hi + LIMIT_TOL:
        raise ValidationError(
            f"{path} 与模型硬限位 [{lo_m}, {hi_m}] ({unit}) 无交集",
            field=path, joint=name, requested=[req_lo, req_hi],
            model_limits=[lo_m, hi_m], unit=unit, error_code="OUT_OF_RANGE",
        )
    if eff_lo > eff_hi:
        mid = 0.5 * (eff_lo + eff_hi)
        eff_lo = eff_hi = float(np.clip(mid, lo_m, hi_m))
    return float(eff_lo), float(eff_hi)


def resolve_bounds_envelope(
    fixed_joints: Any,
    joint_bounds: Any,
    model: RobotModel,
    ref_q: np.ndarray | None,
    *,
    field_prefix: str = "",
) -> tuple[np.ndarray, np.ndarray, dict[str, float], list[str]]:
    """Resolve effective hard [lower, upper] bounds from fixed_joints + joint_bounds."""
    fixed_prefix = f"{field_prefix}fixed_joints" if field_prefix else "fixed_joints"
    bounds_prefix = f"{field_prefix}joint_bounds" if field_prefix else "joint_bounds"
    fixed = _validate_fixed_joints(fixed_joints, model, field_prefix=fixed_prefix)
    lower = np.asarray(model.joint_lower, dtype=float).copy()
    upper = np.asarray(model.joint_upper, dtype=float).copy()
    name_to_idx = {name: i for i, name in enumerate(model.joint_names)}
    constrained_names: list[str] = []

    if joint_bounds is not None:
        if not isinstance(joint_bounds, dict):
            raise ValidationError(f"{bounds_prefix} 必须为关节名到区间定义的映射", field=bounds_prefix)
        unknown = sorted(k for k in joint_bounds if k not in name_to_idx)
        if unknown:
            raise ValidationError(
                f"{bounds_prefix} 包含未知关节名称",
                field=bounds_prefix, unknown_joints=unknown,
                allowed_joints=list(model.joint_names),
            )
        for name, spec in joint_bounds.items():
            idx = name_to_idx[name]
            eff_lo, eff_hi = _resolve_single_bound(name, spec, idx, model, ref_q, bounds_prefix)
            lower[idx] = eff_lo
            upper[idx] = eff_hi
            constrained_names.append(name)

    for name, val in fixed.items():
        idx = name_to_idx[name]
        if val < lower[idx] - LIMIT_TOL or val > upper[idx] + LIMIT_TOL:
            raise ValidationError(
                f"{fixed_prefix}.{name}={val} 与 {bounds_prefix}.{name}=[{lower[idx]}, {upper[idx]}] 冲突",
                joint=name, fixed_value=val, bounds=[float(lower[idx]), float(upper[idx])],
            )
        lower[idx] = val
        upper[idx] = val
        if name not in constrained_names:
            constrained_names.append(name)

    return lower, upper, fixed, constrained_names


@dataclass
class ResolvedStage:
    name: str
    lower: np.ndarray
    upper: np.ndarray
    fixed_joints: dict[str, float]
    constrained_names: list[str]
    random_starts: int | None
    max_iterations: int | None
    timeout_s: float | None
    stop_on_converged: bool


def resolve_stages(
    *,
    fixed_joints: Any,
    joint_bounds: Any,
    constraint_stages: Any,
    model: RobotModel,
    ref_q: np.ndarray | None,
) -> list[ResolvedStage]:
    """Validate and build ordered hard-constraint stages without ever relaxing top-level hard bounds."""
    base_lo, base_hi, base_fixed, base_names = resolve_bounds_envelope(
        fixed_joints, joint_bounds, model, ref_q
    )
    if constraint_stages is None:
        return [
            ResolvedStage(
                name="constrained" if (base_fixed or base_names) else "default",
                lower=base_lo,
                upper=base_hi,
                fixed_joints=base_fixed,
                constrained_names=base_names,
                random_starts=None,
                max_iterations=None,
                timeout_s=None,
                stop_on_converged=True,
            )
        ]

    if not isinstance(constraint_stages, list) or not constraint_stages:
        raise ValidationError("constraint_stages 必须为非空阶段列表", field="constraint_stages")

    has_top_hard = bool(fixed_joints) or bool(joint_bounds)
    stages: list[ResolvedStage] = []
    for s_idx, raw_stage in enumerate(constraint_stages):
        prefix = f"constraint_stages[{s_idx}]."
        if not isinstance(raw_stage, dict):
            raise ValidationError(f"constraint_stages[{s_idx}] 必须为对象", field=f"constraint_stages[{s_idx}]")
        unknown_keys = sorted(set(raw_stage) - ALLOWED_STAGE_KEYS)
        if unknown_keys:
            raise ValidationError(
                f"constraint_stages[{s_idx}] 包含未知字段: {unknown_keys}",
                field=f"constraint_stages[{s_idx}]",
                unknown_keys=unknown_keys,
                allowed_keys=sorted(ALLOWED_STAGE_KEYS),
            )
        stage_name = raw_stage.get("name") or f"stage_{s_idx + 1}"
        if not isinstance(stage_name, str) or not stage_name.strip():
            raise ValidationError(f"{prefix}name 必须为非空字符串", field=f"{prefix}name")

        s_lo, s_hi, s_fixed, s_names = resolve_bounds_envelope(
            raw_stage.get("fixed_joints"),
            raw_stage.get("joint_bounds"),
            model,
            ref_q,
            field_prefix=prefix,
        )
        # Never silently relax caller's top-level hard constraints
        if has_top_hard:
            for i, jname in enumerate(model.joint_names):
                if s_lo[i] < base_lo[i] - LIMIT_TOL or s_hi[i] > base_hi[i] + LIMIT_TOL:
                    raise ValidationError(
                        f"阶段 {stage_name} 试图放宽顶层硬约束（关节 {jname}）",
                        stage=stage_name,
                        joint=jname,
                        stage_bounds=[float(s_lo[i]), float(s_hi[i])],
                        top_level_bounds=[float(base_lo[i]), float(base_hi[i])],
                    )

        rs = raw_stage.get("random_starts")
        if rs is not None:
            if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0 or rs > 1000:
                raise ValidationError(f"{prefix}random_starts 必须为 0..1000 的整数", field=f"{prefix}random_starts")
        mi = raw_stage.get("max_iterations")
        if mi is not None:
            if isinstance(mi, bool) or not isinstance(mi, int) or mi < 1 or mi > 100000:
                raise ValidationError(f"{prefix}max_iterations 必须为 >=1 的整数", field=f"{prefix}max_iterations")
        ts = raw_stage.get("timeout_s")
        if ts is not None:
            ts = _finite_number(ts, f"{prefix}timeout_s")
            if ts <= 0:
                raise ValidationError(f"{prefix}timeout_s 必须为正", field=f"{prefix}timeout_s", value=ts)
        stop_on_conv = bool(raw_stage.get("stop_on_converged", True))

        stages.append(
            ResolvedStage(
                name=stage_name.strip(),
                lower=s_lo,
                upper=s_hi,
                fixed_joints=s_fixed,
                constrained_names=s_names,
                random_starts=rs,
                max_iterations=mi,
                timeout_s=ts,
                stop_on_converged=stop_on_conv,
            )
        )
    return stages


@dataclass
class ResolvedRanking:
    enabled: bool
    priority_indices: list[int]
    diversity_indices: list[int]
    scales: np.ndarray
    weights: dict[str, float]
    diversity_weight: float
    rule_name: str


def resolve_ranking(
    candidate_ranking: Any,
    *,
    model: RobotModel,
    joint_scales: np.ndarray | None,
    default_priority_names: list[str],
    has_constraints_or_ref: bool,
) -> ResolvedRanking:
    """Validate soft ranking preferences and compute dimensionless normalization scales."""
    name_to_idx = {name: i for i, name in enumerate(model.joint_names)}
    model_ranges = np.asarray(model.joint_upper, dtype=float) - np.asarray(model.joint_lower, dtype=float)
    default_scales = np.where(model_ranges > 1e-12, model_ranges, 1.0)
    if joint_scales is not None:
        scales = np.asarray(joint_scales, dtype=float).copy()
    else:
        scales = default_scales.copy()

    if candidate_ranking is None:
        if not has_constraints_or_ref:
            return ResolvedRanking(
                enabled=False,
                priority_indices=[],
                diversity_indices=list(range(model.dof)),
                scales=scales,
                weights=dict(DEFAULT_RANKING_WEIGHTS),
                diversity_weight=DEFAULT_DIVERSITY_WEIGHT,
                rule_name="legacy_pose_cost",
            )
        pri_idx = [name_to_idx[n] for n in default_priority_names if n in name_to_idx]
        div_idx = pri_idx if pri_idx else list(range(model.dof))
        return ResolvedRanking(
            enabled=True,
            priority_indices=pri_idx,
            diversity_indices=div_idx,
            scales=scales,
            weights=dict(DEFAULT_RANKING_WEIGHTS),
            diversity_weight=DEFAULT_DIVERSITY_WEIGHT,
            rule_name="normalized_displacement_margin_pose_mmr",
        )

    if not isinstance(candidate_ranking, dict):
        raise ValidationError("candidate_ranking 必须为对象", field="candidate_ranking")
    unknown_keys = sorted(set(candidate_ranking) - ALLOWED_RANKING_KEYS)
    if unknown_keys:
        raise ValidationError(
            f"candidate_ranking 包含未知字段: {unknown_keys}",
            field="candidate_ranking",
            unknown_keys=unknown_keys,
            allowed_keys=sorted(ALLOWED_RANKING_KEYS),
        )

    def _validate_joint_list(raw: Any, field_name: str) -> list[int]:
        if raw is None:
            return []
        if not isinstance(raw, (list, tuple)) or any(not isinstance(x, str) for x in raw):
            raise ValidationError(f"candidate_ranking.{field_name} 必须为关节名字符串列表", field=f"candidate_ranking.{field_name}")
        unknown = sorted(x for x in raw if x not in name_to_idx)
        if unknown:
            raise ValidationError(
                f"candidate_ranking.{field_name} 包含未知关节名",
                field=f"candidate_ranking.{field_name}",
                unknown_joints=unknown,
                allowed_joints=list(model.joint_names),
            )
        return list(dict.fromkeys(name_to_idx[x] for x in raw))

    pri_idx = _validate_joint_list(candidate_ranking.get("priority_joints"), "priority_joints")
    if not pri_idx and default_priority_names:
        pri_idx = [name_to_idx[n] for n in default_priority_names if n in name_to_idx]
    div_idx = _validate_joint_list(candidate_ranking.get("diversity_joints"), "diversity_joints")
    if not div_idx:
        div_idx = pri_idx if pri_idx else list(range(model.dof))

    raw_scales = candidate_ranking.get("displacement_scales")
    if raw_scales is not None:
        if not isinstance(raw_scales, dict):
            raise ValidationError("candidate_ranking.displacement_scales 必须为关节名到正数的映射")
        unknown = sorted(k for k in raw_scales if k not in name_to_idx)
        if unknown:
            raise ValidationError(
                "candidate_ranking.displacement_scales 包含未知关节名",
                unknown_joints=unknown,
                allowed_joints=list(model.joint_names),
            )
        for jname, sval in raw_scales.items():
            val = _finite_number(sval, f"candidate_ranking.displacement_scales.{jname}")
            if val <= 0:
                raise ValidationError(
                    f"candidate_ranking.displacement_scales.{jname} 必须为正",
                    value=val,
                )
            scales[name_to_idx[jname]] = val

    weights = dict(DEFAULT_RANKING_WEIGHTS)
    raw_weights = candidate_ranking.get("weights")
    if raw_weights is not None:
        if not isinstance(raw_weights, dict):
            raise ValidationError("candidate_ranking.weights 必须为对象")
        unknown_w = sorted(set(raw_weights) - ALLOWED_WEIGHT_KEYS)
        if unknown_w:
            raise ValidationError(
                f"candidate_ranking.weights 包含未知权重项: {unknown_w}",
                allowed_keys=sorted(ALLOWED_WEIGHT_KEYS),
            )
        for k, v in raw_weights.items():
            w = _finite_number(v, f"candidate_ranking.weights.{k}")
            if w < 0:
                raise ValidationError(f"candidate_ranking.weights.{k} 不得为负", value=w)
            weights[k] = w

    div_weight = DEFAULT_DIVERSITY_WEIGHT
    if "diversity_weight" in candidate_ranking and candidate_ranking["diversity_weight"] is not None:
        div_weight = _finite_number(candidate_ranking["diversity_weight"], "candidate_ranking.diversity_weight")
        if div_weight < 0:
            raise ValidationError("candidate_ranking.diversity_weight 不得为负", value=div_weight)

    return ResolvedRanking(
        enabled=True,
        priority_indices=pri_idx,
        diversity_indices=div_idx,
        scales=scales,
        weights=weights,
        diversity_weight=div_weight,
        rule_name="normalized_displacement_margin_pose_mmr",
    )


def _normalized_rms(a: np.ndarray, b: np.ndarray, indices: list[int], scales: np.ndarray) -> float:
    if not indices:
        return 0.0
    diff = (a[indices] - b[indices]) / scales[indices]
    return float(np.sqrt(np.mean(diff ** 2)))


def _limit_margin_penalty(q: np.ndarray, model: RobotModel, free_indices: list[int]) -> float:
    lo = np.asarray(model.joint_lower, dtype=float)
    hi = np.asarray(model.joint_upper, dtype=float)
    min_norm = 1.0
    evaluated = False
    for i in free_indices:
        span = float(hi[i] - lo[i])
        if span <= 1e-12:
            continue
        evaluated = True
        margin = float(min(q[i] - lo[i], hi[i] - q[i]))
        norm_margin = max(0.0, min(1.0, (2.0 * margin) / span))
        if norm_margin < min_norm:
            min_norm = norm_margin
    return 0.0 if not evaluated else float(1.0 - min_norm)


def rank_and_select_candidates(
    candidates: list[Any],
    *,
    model: RobotModel,
    mode: str,
    position_tolerance: float,
    orientation_tolerance: float,
    ref_q: np.ndarray | None,
    ranking: ResolvedRanking,
    stage_lower: np.ndarray,
    stage_upper: np.ndarray,
    include_alternatives: bool,
    max_solutions: int,
) -> tuple[Any | None, list[dict[str, Any]], list[float]]:
    """Deterministically rank valid candidates and select diverse alternatives via MMR."""
    if not candidates:
        return None, [], []

    free_indices = [i for i in range(model.dof) if float(stage_upper[i] - stage_lower[i]) > FIXED_TOL]
    w = ranking.weights

    scored: list[tuple[tuple[float, float, int, int, int], float, Any]] = []
    for cand in candidates:
        pri_disp = _normalized_rms(cand.q, ref_q, ranking.priority_indices, ranking.scales) if ref_q is not None else 0.0
        cont_disp = _normalized_rms(cand.q, ref_q, free_indices, ranking.scales) if ref_q is not None else 0.0
        mar_pen = _limit_margin_penalty(cand.q, model, free_indices)
        if mode == "position":
            pose_term = float(cand.position_error / position_tolerance)
        else:
            pose_term = 0.5 * (
                float(cand.position_error / position_tolerance)
                + float(cand.orientation_error / orientation_tolerance)
            )
        rank_score = (
            w["priority_displacement"] * pri_disp
            + w["continuity"] * cont_disp
            + w["limit_margin"] * mar_pen
            + w["pose_error"] * pose_term
        )
        key = (rank_score, cand.cost, cand.seed_index, cand.iteration, cand.eval_order)
        scored.append((key, rank_score, cand))

    scored.sort(key=lambda item: item[0])
    best_key, best_rank, best_cand = scored[0]
    remaining = list(scored[1:])

    selected_cands = [best_cand]
    selected_ranks = [best_rank]
    alternatives: list[dict[str, Any]] = []

    if include_alternatives and remaining:
        div_idx = [i for i in ranking.diversity_indices if i in free_indices] or free_indices
        for _ in range(min(int(max_solutions), len(remaining))):
            best_pos = 0
            best_mmr_key = None
            for idx, (s_key, r_score, cand) in enumerate(remaining):
                if div_idx:
                    min_dist = min(
                        _normalized_rms(cand.q, sel.q, div_idx, ranking.scales)
                        for sel in selected_cands
                    )
                else:
                    min_dist = 0.0
                eff = r_score - ranking.diversity_weight * min_dist
                mmr_key = (eff, r_score, cand.cost, cand.seed_index, cand.iteration, cand.eval_order)
                if best_mmr_key is None or mmr_key < best_mmr_key:
                    best_mmr_key = mmr_key
                    best_pos = idx
            _, chosen_rank, chosen = remaining.pop(best_pos)
            selected_cands.append(chosen)
            selected_ranks.append(chosen_rank)
            alternatives.append({
                "joint_positions": chosen.q.copy(),
                "position_error_m": chosen.position_error,
                "orientation_error_rad": chosen.orientation_error,
                "score": float(chosen_rank),
            })

    return best_cand, alternatives, selected_ranks


def joint_displacement_report(
    q: np.ndarray | None,
    ref_q: np.ndarray | None,
    model: RobotModel,
    joint_names: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Report signed per-joint displacement from reference_q in native units (m or rad)."""
    if q is None or ref_q is None:
        return {}
    units = _joint_units(model)
    name_to_idx = {name: i for i, name in enumerate(model.joint_names)}
    selected = joint_names if joint_names else list(model.joint_names)
    out: dict[str, dict[str, Any]] = {}
    for name in selected:
        if name not in name_to_idx:
            continue
        idx = name_to_idx[name]
        out[name] = {
            "delta": round(float(q[idx] - ref_q[idx]), 6),
            "unit": units[idx],
        }
    return out
