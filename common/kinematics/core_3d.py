"""common.kinematics.core_3d — 通用三维串联链运动学（V9.2 实现）。

本模块只依赖 ``core`` 数据类型与 NumPy，不依赖 MCP/Executor。平面
``common.kinematics.core`` 保持原样；本模块提供四个新技能的核心算法：

- 三维 FK：``forward_kinematics_3d``
- 6×N 几何 Jacobian：``compute_jacobian_6d``
- position / full-pose 加权 DLS IK：``inverse_kinematics_3d``
- 双分支可达性：``check_reachability_3d``

约定与 V9.2 §4 一致：base 系、xyzw 四元数、m/rad；关节 ``axis`` 在关节
零位系表达；revolute 施加 ``Rot(axis,q)``，prismatic 施加
``Trans(axis*q)``。
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from core import (
    JointModel, JointType, Pose, RobotModel, ValidationError,
    quat_conjugate, quat_multiply, quat_to_rotmat, rotmat_to_quat,
)
from core.exceptions import ExecutionError

from .._validation import as_finite_array, as_vector

DEFAULT_POSITION_TOLERANCE = 1e-3
DEFAULT_ORIENTATION_TOLERANCE = 1e-3
DEFAULT_MAX_ITERATIONS = 300
DEFAULT_DAMPING = 1e-3
DEFAULT_RANDOM_STARTS = 12
MIN_DAMPING = 1e-6
MAX_DAMPING = 1e3
MAX_DAMPING_ATTEMPTS = 15
MAX_BACKTRACK_ATTEMPTS = 10
RANDOM_SEED = 7
RANK_ABS_TOL = 1e-12
RANK_REL_TOL = 1e-9
SIGMA_THR = 1e-6
DEDUP_TOL = 1e-6
LIMIT_TOL = 1e-9
GEOMETRIC_NUM_MARGIN = 1e-9

STATUS_CONVERGED = "CONVERGED"
STATUS_GEOMETRIC = "GEOMETRICALLY_UNREACHABLE"
STATUS_TIMEOUT = "TIMEOUT"
STATUS_MAX_ITERATIONS = "MAX_ITERATIONS"
STATUS_SINGULAR_STALL = "SINGULAR_STALL"

SEED_CONVERGED = "SEED_CONVERGED"
SEED_MAX_ITERATIONS = "SEED_MAX_ITERATIONS"
SEED_STALL = "SEED_STALL"
SEED_DEADLINE_INTERRUPTED = "SEED_DEADLINE_INTERRUPTED"


@dataclass
class FK3DResult:
    end_effector_pose: Pose
    joint_origins_base: np.ndarray
    joint_axes_base: np.ndarray


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    K = _skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _origin_transform(joint: JointModel) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_rotmat(joint.origin_quaternion)
    T[:3, 3] = joint.origin_position
    return T


def _joint_motion(joint: JointModel, q: float) -> np.ndarray:
    M = np.eye(4)
    if joint.joint_type == JointType.REVOLUTE:
        M[:3, :3] = _axis_angle_rotation(joint.axis, q)
    else:
        M[:3, 3] = joint.axis * q
    return M


def require_serial_chain(model: RobotModel) -> RobotModel:
    """校验模型为 serial_chain，并返回同一模型。"""
    if not isinstance(model, RobotModel):
        raise ValidationError("robot_model 必须为 RobotModel", actual=type(model).__name__)
    if model.kinematics_type != "serial_chain":
        raise ValidationError(
            "三维运动学技能要求 serial_chain 模型", kinematics_type=model.kinematics_type)
    if not model.joints:
        raise ValidationError("serial_chain 模型缺少 joints")
    return model


def validate_target_pose(target: Pose, model: RobotModel) -> np.ndarray:
    """严格校验目标位姿与 base_frame 匹配，返回归一化四元数。"""
    require_serial_chain(model)
    if not isinstance(target, Pose):
        raise ValidationError("target_pose 必须为 Pose", actual=type(target).__name__)
    if not target.valid:
        raise ValidationError("target_pose.valid 必须为 true")
    if target.frame_id != model.base_frame:
        raise ValidationError(
            "target_pose.frame_id 与 robot_model.base_frame 不一致",
            expected=model.base_frame, actual=target.frame_id)
    position = as_vector(target.position, "target_pose.position", length=3)
    quaternion = as_vector(target.orientation, "target_pose.orientation", length=4)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValidationError("target_pose.orientation 不得为零四元数")
    if not np.isfinite(target.timestamp):
        raise ValidationError("target_pose.timestamp 必须为有限值")
    return quaternion / norm


def validate_joint_vector(value: Any, model: RobotModel, name: str = "joint_positions") -> np.ndarray:
    return as_vector(value, name, length=model.dof)


def _validate_scalar(value: Any, name: str, *, positive: bool = True) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
        raise ValidationError(f"{name} 必须为有限数值")
    value = float(value)
    if positive and value <= 0:
        raise ValidationError(f"{name} 必须为正", value=value)
    return value


def _spd_matrix(value: Any, dimension: int, name: str) -> np.ndarray:
    """(dim,) 正对角向量或 (dim,dim) SPD → 矩阵。"""
    if value is None:
        return np.eye(dimension)
    array = as_finite_array(value, name)
    if array.shape == (dimension,):
        if np.any(array <= 0):
            raise ValidationError(f"{name} 对角项必须为正")
        return np.diag(array)
    if array.shape != (dimension, dimension):
        raise ValidationError(f"{name} 形状必须为 ({dimension},) 或 ({dimension},{dimension})",
                              shape=array.shape)
    if not np.allclose(array, array.T, atol=1e-12, rtol=0):
        raise ValidationError(f"{name} 必须为对称矩阵")
    eigenvalues = np.linalg.eigvalsh(array)
    if np.any(eigenvalues <= 0):
        raise ValidationError(f"{name} 必须为 SPD（正定）", min_eigenvalue=float(eigenvalues.min()))
    return array


def _spd_sqrt(matrix: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(matrix)
    return V @ np.diag(np.sqrt(w)) @ V.T


def geometric_bound_m(model: RobotModel) -> float:
    """V9.2 §4.9 的位置上界 B。"""
    require_serial_chain(model)
    total = 0.0
    for joint in model.joints:
        total += float(np.linalg.norm(joint.origin_position))
        if joint.joint_type == JointType.PRISMATIC:
            total += max(abs(joint.lower), abs(joint.upper))
    total += float(np.linalg.norm(model.end_effector_offset[:3, 3]))
    return total


def _characteristic_length(model: RobotModel, explicit: Any):
    if explicit is not None:
        length = _validate_scalar(explicit, "characteristic_length_m", positive=True)
        return length, True
    bound = geometric_bound_m(model)
    if bound > 0:
        return bound, True
    return None, False


def _joint_scales(value: Any, model: RobotModel) -> np.ndarray:
    if value is None:
        return np.ones(model.dof)
    array = as_vector(value, "joint_scales", length=model.dof)
    if np.any(array <= 0):
        raise ValidationError("joint_scales 必须全为正")
    return array


def forward_kinematics_3d(q: Any, model: RobotModel) -> FK3DResult:
    """三维串联链 FK，返回末端位姿与 base 系关节原点/轴。"""
    require_serial_chain(model)
    q = validate_joint_vector(q, model)
    F = np.eye(4)
    n = model.dof
    origins = np.zeros((n, 3))
    axes = np.zeros((n, 3))
    for i, joint in enumerate(model.joints):
        A = F @ _origin_transform(joint)
        origins[i] = A[:3, 3]
        axis = A[:3, :3] @ joint.axis
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-12:
            raise ValidationError("关节轴变换后退化为零向量", joint=joint.name)
        axes[i] = axis / norm
        F = A @ _joint_motion(joint, float(q[i]))
    T_ee = F @ model.end_effector_offset
    pose = Pose(
        position=T_ee[:3, 3],
        orientation=rotmat_to_quat(T_ee[:3, :3]),
        frame_id=model.base_frame,
        valid=True,
    )
    return FK3DResult(pose, origins, axes)


def _fk_internal(q: np.ndarray, model: RobotModel):
    F = np.eye(4)
    n = model.dof
    origins = np.zeros((n, 3))
    axes = np.zeros((n, 3))
    for i, joint in enumerate(model.joints):
        A = F @ _origin_transform(joint)
        origins[i] = A[:3, 3]
        axis = A[:3, :3] @ joint.axis
        norm = float(np.linalg.norm(axis))
        axes[i] = axis / norm
        F = A @ _joint_motion(joint, float(q[i]))
    T_ee = F @ model.end_effector_offset
    return T_ee, origins, axes


def _quaternion_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    q_err = quat_multiply(target, quat_conjugate(current))
    q_err = q_err / np.linalg.norm(q_err)
    if q_err[3] < 0:
        q_err = -q_err
    v = q_err[:3]
    w = float(q_err[3])
    v_norm = float(np.linalg.norm(v))
    if v_norm <= 1e-15:
        return np.zeros(3)
    if abs(w) > 1e-12:
        theta = 2.0 * np.arctan2(v_norm, w)
        return theta * v / v_norm
    # π 分支：确定性选择首个有效分量为正
    index = next((i for i, component in enumerate(v) if abs(component) > 1e-12), 0)
    if v[index] < 0:
        v = -v
    return np.pi * v / float(np.linalg.norm(v))


def _right_jacobian_inverse(e_o: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(e_o))
    K = _skew(e_o)
    if theta <= 1e-4:
        a = 1.0 / 12.0 + theta ** 2 / 720.0 + theta ** 4 / 30240.0
    elif abs(theta - np.pi) <= 1e-12:
        a = 1.0 / (np.pi ** 2)
    else:
        a = (1.0 - (theta / 2.0) / np.tan(theta / 2.0)) / (theta ** 2)
    return np.eye(3) + 0.5 * K + a * (K @ K)


def _orientation_angle(e_o: np.ndarray) -> float:
    return float(np.linalg.norm(e_o))


def compute_jacobian_6d(
    q: Any,
    model: RobotModel,
    characteristic_length_m: Any = None,
    joint_scales: Any = None,
    rank_relative_tolerance: float = RANK_REL_TOL,
    rank_absolute_tolerance: float = RANK_ABS_TOL,
) -> dict[str, Any]:
    """6×N 几何 Jacobian 与归一化奇异性诊断。"""
    require_serial_chain(model)
    q = validate_joint_vector(q, model)
    rel_tol = _validate_scalar(rank_relative_tolerance, "rank_relative_tolerance", positive=True)
    abs_tol = _validate_scalar(rank_absolute_tolerance, "rank_absolute_tolerance", positive=True)
    scales = _joint_scales(joint_scales, model)
    T_ee, origins, axes = _fk_internal(q, model)
    p_e = T_ee[:3, 3]
    J = np.zeros((6, model.dof))
    for i, joint in enumerate(model.joints):
        z = axes[i]
        p = origins[i]
        if joint.joint_type == JointType.REVOLUTE:
            J[:3, i] = np.cross(z, p_e - p)
            J[3:, i] = z
        else:
            J[:3, i] = z
    Jv = J[:3].copy()
    Jw = J[3:].copy()

    length, scale_available = _characteristic_length(model, characteristic_length_m)
    if scale_available:
        T_x = np.diag([1.0 / length, 1.0 / length, 1.0 / length, 1.0, 1.0, 1.0])
        normalized = T_x @ J @ np.diag(scales)
        singular_values = np.linalg.svd(normalized, compute_uv=False)
        sigma1 = float(singular_values[0])
        rank_tol = max(abs_tol, rel_tol * sigma1)
        rank = int(np.count_nonzero(singular_values > rank_tol))
        r_svd = min(6, model.dof)
        is_singular = bool(rank < r_svd)
        condition = (float(sigma1 / singular_values[r_svd - 1])
                     if rank == r_svd and singular_values[r_svd - 1] > 0 else None)
    else:
        normalized = None
        singular_values = None
        rank_tol = None
        rank = None
        is_singular = None
        condition = None
    return {
        "jacobian": J,
        "linear_jacobian": Jv,
        "angular_jacobian": Jw,
        "normalized_jacobian": normalized,
        "characteristic_length_m": length,
        "diagnostic_scale_available": scale_available,
        "joint_scales": scales,
        "rank": rank,
        "task_dimension": 6,
        "is_singular": is_singular,
        "is_task_underactuated": bool(model.dof < 6),
        "singular_values": singular_values,
        "rank_tolerance": rank_tol,
        "singular_threshold": rank_tol,
        "condition_number": condition,
    }


def _svd_rank(J: np.ndarray):
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    if s.size == 0:
        return U[:, :0], s[:0], Vt[:0, :], 0, 0.0
    sigma1 = float(s[0])
    tol = max(RANK_ABS_TOL, RANK_REL_TOL * sigma1)
    rank = int(np.count_nonzero(s > tol))
    return U[:, :rank], s[:rank], Vt[:rank, :], rank, tol


def _mp_solve(J: np.ndarray, b: np.ndarray) -> np.ndarray:
    U, s, Vt, rank, _ = _svd_rank(J)
    if rank == 0:
        return np.zeros(J.shape[1])
    return Vt.T @ ((U.T @ b) / s)


def _dls_solve(J: np.ndarray, b: np.ndarray, damping: float) -> np.ndarray:
    if damping == 0.0:
        return _mp_solve(J, b)
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    factors = s / (s ** 2 + damping ** 2)
    return Vt.T @ (factors * (U.T @ b))


def _task_weight_matrix(mode: str, position_tolerance: float,
                        orientation_tolerance: float, task_weights: Any) -> np.ndarray:
    """只依赖任务权重与容差的 W_x，可在不计算 Jacobian 时用于初始评分。"""
    m = 3 if mode == "position" else 6
    omega = _spd_matrix(task_weights, m, "task_weights")
    return _spd_sqrt(omega) @ np.diag(
        [1.0 / position_tolerance] * 3
        + ([1.0 / orientation_tolerance] * 3 if mode == "full_pose" else []))


def _weighted_system(
    J_ik: np.ndarray,
    e: np.ndarray,
    mode: str,
    model: RobotModel,
    position_tolerance: float,
    orientation_tolerance: float,
    task_weights: Any,
    joint_weights: Any,
    joint_scales: np.ndarray,
):
    W_x = _task_weight_matrix(mode, position_tolerance, orientation_tolerance, task_weights)
    W_q = _spd_matrix(joint_weights, model.dof, "joint_weights")
    S = np.diag(joint_scales)
    J_q = J_ik @ S
    A = W_x @ J_q
    J_z = A @ np.linalg.solve(W_q, np.eye(model.dof))
    b = W_x @ e
    return W_x, W_q, S, J_z, b


def _cost(W_x: np.ndarray, e: np.ndarray) -> float:
    return float(np.dot(W_x @ e, W_x @ e))


@dataclass
class _Candidate:
    q: np.ndarray
    cost: float
    seed_index: int
    iteration: int
    eval_order: int
    damping: float
    position_error: float
    orientation_error: float


def _candidate_sort_key(candidate: _Candidate):
    return (candidate.cost, candidate.seed_index, candidate.iteration, candidate.eval_order)


def _deduplicate(candidates: list[_Candidate], scales: np.ndarray) -> list[_Candidate]:
    ordered = sorted(candidates, key=_candidate_sort_key)
    kept: list[_Candidate] = []
    inverse_scales = 1.0 / scales
    for candidate in ordered:
        if any(float(np.linalg.norm(inverse_scales * (candidate.q - other.q))) <= DEDUP_TOL
               for other in kept):
            continue
        kept.append(candidate)
    return kept


def _target_errors(target_position: np.ndarray, target_quat: np.ndarray,
                   T_ee: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    position_error = target_position - T_ee[:3, 3]
    current_quat = rotmat_to_quat(T_ee[:3, :3])
    orientation_error = _quaternion_error(target_quat, current_quat)
    return (position_error, orientation_error,
            float(np.linalg.norm(position_error)), _orientation_angle(orientation_error))


def _mode_error(mode: str, e_p: np.ndarray, e_o: np.ndarray) -> np.ndarray:
    return e_p if mode == "position" else np.concatenate([e_p, e_o])


def _mode_jacobian(mode: str, J_geom: np.ndarray, e_o: np.ndarray,
                   large_rotation_correction: bool):
    Jv = J_geom[:3]
    Jw = J_geom[3:]
    if mode == "position":
        return Jv, 1.0, False
    theta = _orientation_angle(e_o)
    exact_pi = theta >= np.pi - 1e-12
    numerical_band = large_rotation_correction and theta >= np.pi - 1e-3
    if large_rotation_correction and not numerical_band:
        return np.vstack([Jv, _right_jacobian_inverse(e_o) @ Jw]), 1.0, False
    return np.vstack([Jv, Jw]), (0.5 if (exact_pi or numerical_band) else 1.0), numerical_band


def _solve_ik_internal(
    target_pose: Pose,
    model: RobotModel,
    *,
    mode: str,
    position_tolerance: float,
    orientation_tolerance: float,
    max_iterations: int,
    damping: float,
    random_starts: int,
    task_weights: Any,
    joint_weights: Any,
    joint_scales: Any,
    seed_q: Any,
    include_alternatives: bool,
    max_solutions: int,
    large_rotation_correction: bool,
    characteristic_length_m: Any,
    deadline: float | None = None,
    global_deadline: float | None = None,
    max_damping_attempts: int = MAX_DAMPING_ATTEMPTS,
    clock: Any = time.perf_counter,
    timeout_s: float | None = None,
    start_time: float | None = None,
    prevalidated: bool = False,
    active_lower: np.ndarray | None = None,
    active_upper: np.ndarray | None = None,
    return_candidates: bool = False,
) -> dict[str, Any]:
    if prevalidated:
        # Reachability 已在共享计时起点前完成 target/几何/权重/尺度校验；
        # 这里只做无副作用的数值读取，避免把几何预处理重复计入预算。
        target_quat = np.asarray(target_pose.orientation, dtype=float)
        target_quat = target_quat / float(np.linalg.norm(target_quat))
        target_position = np.asarray(target_pose.position, dtype=float)
        scales = _joint_scales(joint_scales, model)
        resolved_characteristic_length = characteristic_length_m
    else:
        target_quat = validate_target_pose(target_pose, model)
        target_position = np.asarray(target_pose.position, dtype=float)
        scales = _joint_scales(joint_scales, model)
        mode_dim = 3 if mode == "position" else 6
        # 输入参数校验必须在计时开始前完成。
        _spd_matrix(task_weights, mode_dim, "task_weights")
        _spd_matrix(joint_weights, model.dof, "joint_weights")
        resolved_characteristic_length = _characteristic_length(
            model, characteristic_length_m)[0]
        if seed_q is not None:
            as_vector(seed_q, "seed_q", length=model.dof)
    if not isinstance(max_iterations, (int, np.integer)) or int(max_iterations) < 1:
        raise ValidationError("max_iterations 必须 >= 1")
    if not isinstance(random_starts, (int, np.integer)) or int(random_starts) < 0:
        raise ValidationError("random_starts 必须 >= 0")
    if timeout_s is not None:
        timeout_s = _validate_scalar(timeout_s, "timeout_s")
    if prevalidated:
        bound = None
        distance = None
    else:
        bound = geometric_bound_m(model)
        distance = float(np.linalg.norm(target_position))
    if not prevalidated and distance > bound + position_tolerance + GEOMETRIC_NUM_MARGIN:
        return {
            "status": STATUS_GEOMETRIC,
            "joint_positions": None,
            "converged": False,
            "position_error_m": None,
            "orientation_error_rad": None,
            "iterations": 0,
            "candidate_count": 0,
            "alternatives": [],
            "best_attempt_joint_positions": None,
            "best_attempt_position_error_m": None,
            "best_attempt_orientation_error_rad": None,
            "seed_status_counts": {},
            "final_damping": None,
            "diagnostic_configuration": None,
            "diagnostic_scale_available": None,
            "condition_number": None,
            "singular_at_solution": None,
            "stall_reason": None,
            "redundancy_optimized": False,
            "primary_task_full_row_rank": None,
            "primary_task_exact": None,
            "least_squares_projection_preserved": None,
            "null_space_dimension": None,
            "rank_z": None,
            "sigma_min_z": None,
            "sigma_ratio_z": None,
            "near_singular": None,
            "budget_exhausted": False,
            "position_reachable": False,
            "pose_reachable": (False if mode == "full_pose" else None),
            "reachability_evidence": "position_workspace_upper_bound",
            "seed_status_counts": {},
        }

    # 计时起点：输入校验与共享几何上界检查之后。
    if deadline is None and timeout_s is not None:
        t0 = clock() if start_time is None else float(start_time)
        deadline = t0 + timeout_s
    if global_deadline is None and deadline is not None:
        global_deadline = deadline

    lower = np.asarray(model.joint_lower if active_lower is None else active_lower, dtype=float)
    upper = np.asarray(model.joint_upper if active_upper is None else active_upper, dtype=float)
    fixed_mask = (upper - lower) <= 1e-15
    free_indices = np.flatnonzero(~fixed_mask)
    has_fixed = bool(
        (active_lower is not None or active_upper is not None)
        and free_indices.size < model.dof
    )

    seeds: list[np.ndarray] = [np.clip(np.asarray(model.home_configuration, dtype=float), lower, upper)]
    if seed_q is not None:
        seeds.append(np.clip(as_vector(seed_q, "seed_q", length=model.dof), lower, upper))
    rng = np.random.default_rng(RANDOM_SEED)
    for _ in range(int(random_starts)):
        seeds.append(np.clip(rng.uniform(lower, upper), lower, upper))
    if has_fixed:
        for s in seeds:
            s[fixed_mask] = lower[fixed_mask]

    started = 0
    seed_counts: dict[str, int] = {}
    valid_candidates: list[_Candidate] = []
    best_attempt: _Candidate | None = None
    interrupted = False
    max_iter_exhausted = False
    stall_reason: str | None = None
    eval_order = 0
    budget_exhausted = False
    seed_terminal: str | None = None
    deadline_counted = False
    now = clock()
    if deadline is not None and now >= deadline:
        budget_exhausted = True
        interrupted = True

    def check_deadline() -> bool:
        nonlocal budget_exhausted
        current = clock()
        if deadline is not None and current >= deadline:
            if global_deadline is None or current >= global_deadline:
                budget_exhausted = True
            return True
        return False

    def mark_seed_deadline() -> None:
        nonlocal interrupted, seed_terminal, deadline_counted
        interrupted = True
        seed_terminal = SEED_DEADLINE_INTERRUPTED
        if not deadline_counted:
            seed_counts[SEED_DEADLINE_INTERRUPTED] = (
                seed_counts.get(SEED_DEADLINE_INTERRUPTED, 0) + 1)
            deadline_counted = True

    for seed_index, seed in enumerate(seeds):
        if interrupted:
            break
        if check_deadline():
            # Seed 间到期是求解级中断；下一个 Seed 尚未启动，不得写入 seed 终态计数。
            interrupted = True
            break
        started += 1
        seed_terminal = None
        deadline_counted = False
        q = np.clip(seed, lower, upper)
        lam = float(np.clip(damping, MIN_DAMPING, MAX_DAMPING))
        # 初始 Seed：FK 前检查 + FK 返回后立即检查；超时结果不得进入候选。
        if check_deadline():
            mark_seed_deadline()
            break
        T_ee, _, _ = _fk_internal(q, model)
        if check_deadline():
            mark_seed_deadline()
            break
        e_p, e_o, pos_err, ori_err = _target_errors(target_position, target_quat, T_ee)
        e = _mode_error(mode, e_p, e_o)
        # V9.2 §4.11：初始评估只依赖 FK 误差与任务权重，不提前计算 Jacobian。
        W_x = _task_weight_matrix(
            mode, position_tolerance, orientation_tolerance, task_weights)
        current_cost = _cost(W_x, e)
        eval_order += 1
        candidate = _Candidate(q.copy(), current_cost, seed_index, 0, eval_order, lam,
                               pos_err, ori_err)
        if best_attempt is None or _candidate_sort_key(candidate) < _candidate_sort_key(best_attempt):
            best_attempt = candidate
        if _converged(mode, pos_err, ori_err, position_tolerance, orientation_tolerance):
            valid_candidates.append(candidate)
            seed_terminal = SEED_CONVERGED
            seed_counts[SEED_CONVERGED] = seed_counts.get(SEED_CONVERGED, 0) + 1
            continue

        if has_fixed and free_indices.size == 0:
            seed_terminal = SEED_STALL
            seed_counts[SEED_STALL] = seed_counts.get(SEED_STALL, 0) + 1
            if stall_reason is None:
                stall_reason = "joint_limit"
            continue

        # 只有初始未收敛时才计算 Jacobian；完成后再检查 Deadline，超时不得进入 DLS。
        J_geom = _geometric_jacobian(q, model)
        if check_deadline():
            mark_seed_deadline()
            break
        J_ik, _, _ = _mode_jacobian(mode, J_geom, e_o, large_rotation_correction)
        W_x, W_q, S, J_z, b = _weighted_system(
            J_ik, e, mode, model, position_tolerance, orientation_tolerance,
            task_weights, joint_weights, scales)

        for iteration in range(1, int(max_iterations) + 1):
            if check_deadline():
                interrupted = True
                seed_terminal = SEED_DEADLINE_INTERRUPTED
                break
            T_ee, _, _ = _fk_internal(q, model)
            e_p, e_o, pos_err, ori_err = _target_errors(target_position, target_quat, T_ee)
            e = _mode_error(mode, e_p, e_o)
            J_geom = _geometric_jacobian(q, model)
            J_ik, alpha, pi_fallback = _mode_jacobian(
                mode, J_geom, e_o, large_rotation_correction)
            W_x, W_q, S, J_z, b = _weighted_system(
                J_ik, e, mode, model, position_tolerance, orientation_tolerance,
                task_weights, joint_weights, scales)
            if has_fixed:
                J_ik_free = J_ik[:, free_indices]
                W_q_free = W_q[np.ix_(free_indices, free_indices)]
                S_free = np.diag(scales[free_indices])
                J_z_step = (W_x @ (J_ik_free @ S_free)) @ np.linalg.solve(
                    W_q_free, np.eye(len(free_indices))
                )
            else:
                J_z_step = J_z
            current_cost = _cost(W_x, e)
            accepted = False
            stall_for_seed = False
            all_trials_clipped = True
            last_J_z = J_z_step
            for attempt in range(1, max_damping_attempts + 1):
                if check_deadline():
                    mark_seed_deadline()
                    break
                last_J_z = J_z_step
                if has_fixed:
                    z_free = _dls_solve(J_z_step, b, lam)
                    delta = np.zeros(model.dof)
                    delta[free_indices] = S_free @ np.linalg.solve(W_q_free, z_free)
                else:
                    z = _dls_solve(J_z, b, lam)
                    delta = S @ np.linalg.solve(W_q, z)
                alpha_try = alpha
                for _ in range(MAX_BACKTRACK_ATTEMPTS):
                    if check_deadline():
                        mark_seed_deadline()
                        break
                    q_try = np.clip(q + alpha_try * delta, lower, upper)
                    if has_fixed:
                        q_try[fixed_mask] = lower[fixed_mask]
                    if not np.allclose(q_try, q, atol=1e-15, rtol=0):
                        all_trials_clipped = False
                    T_try, _, _ = _fk_internal(q_try, model)
                    # 候选 FK 返回后立即检查；超时候选不得进入评分/接受/诊断。
                    if check_deadline():
                        mark_seed_deadline()
                        break
                    e_p_try, e_o_try, pos_try, ori_try = _target_errors(
                        target_position, target_quat, T_try)
                    e_try = _mode_error(mode, e_p_try, e_o_try)
                    cost_try = _cost(W_x, e_try)
                    eval_order += 1
                    candidate_try = _Candidate(
                        q_try.copy(), cost_try, seed_index, iteration, eval_order, lam,
                        pos_try, ori_try)
                    if (best_attempt is None
                            or _candidate_sort_key(candidate_try) < _candidate_sort_key(best_attempt)):
                        best_attempt = candidate_try
                    if cost_try < current_cost:
                        # 提交前最后一次检查：超时不接受该候选。
                        if check_deadline():
                            mark_seed_deadline()
                            break
                        q = q_try
                        accepted = True
                        break
                    alpha_try *= 0.5
                if accepted or interrupted:
                    break
                if lam >= MAX_DAMPING or attempt >= max_damping_attempts:
                    stall_for_seed = True
                    break
                lam = min(10.0 * lam, MAX_DAMPING)
            if interrupted:
                break
            if accepted:
                # final_damping 记录生成该试步的 λ；衰减后的 λ 只用于下一轮迭代。
                step_damping = lam
                lam = max(lam / 3.0, MIN_DAMPING)
                if check_deadline():
                    mark_seed_deadline()
                    break
                T_ee, _, _ = _fk_internal(q, model)
                # 接受后的 FK 返回后再次检查；超时不得登记为 CONVERGED。
                if check_deadline():
                    mark_seed_deadline()
                    break
                e_p, e_o, pos_err, ori_err = _target_errors(target_position, target_quat, T_ee)
                if _converged(mode, pos_err, ori_err, position_tolerance, orientation_tolerance):
                    eval_order += 1
                    candidate = _Candidate(q.copy(), _cost(
                        W_x, _mode_error(mode, e_p, e_o)), seed_index, iteration, eval_order,
                        step_damping, pos_err, ori_err)
                    valid_candidates.append(candidate)
                    seed_terminal = SEED_CONVERGED
                    seed_counts[SEED_CONVERGED] = seed_counts.get(SEED_CONVERGED, 0) + 1
                    break
            else:
                if stall_for_seed:
                    seed_terminal = SEED_STALL
                    seed_counts[SEED_STALL] = seed_counts.get(SEED_STALL, 0) + 1
                    if stall_reason is None:
                        stall_reason = ("joint_limit" if all_trials_clipped
                                        else _stall_reason(q, model, last_J_z))
                    break
        if interrupted:
            mark_seed_deadline()
            break
        if seed_terminal is None:
            seed_counts[SEED_MAX_ITERATIONS] = seed_counts.get(SEED_MAX_ITERATIONS, 0) + 1
            max_iter_exhausted = True

    kept = _deduplicate(valid_candidates, scales)
    best = kept[0] if kept else None
    alternatives = []
    if include_alternatives and best is not None:
        for candidate in kept[1:1 + int(max_solutions)]:
            alternatives.append({
                "joint_positions": candidate.q.copy(),
                "position_error_m": candidate.position_error,
                "orientation_error_rad": candidate.orientation_error,
                "score": candidate.cost,
            })
    diagnostic = best if best is not None else best_attempt
    diagnostic_payload = _diagnose(diagnostic, target_position, target_quat, model, mode,
                                   position_tolerance, orientation_tolerance, task_weights,
                                   joint_weights, scales, resolved_characteristic_length,
                                   large_rotation_correction, is_solution=best is not None)
    if best is not None:
        status = STATUS_CONVERGED
    elif interrupted:
        status = STATUS_TIMEOUT
    elif max_iter_exhausted:
        status = STATUS_MAX_ITERATIONS
    elif started and seed_counts.get(SEED_STALL, 0) == started:
        status = STATUS_SINGULAR_STALL
    else:
        status = STATUS_TIMEOUT if interrupted else STATUS_SINGULAR_STALL
    if best is None and started == 0:
        status = STATUS_TIMEOUT
    if best is None and not (interrupted or max_iter_exhausted or seed_counts.get(SEED_STALL, 0)):
        raise ExecutionError("IK 内部状态不完整")

    if status == STATUS_CONVERGED:
        position_reachable = True
        pose_reachable = (True if mode == "full_pose" else None)
        evidence = "ik_solution"
    elif status == STATUS_GEOMETRIC:
        position_reachable = False
        pose_reachable = False
        evidence = "position_workspace_upper_bound"
    else:
        position_reachable = None
        pose_reachable = None
        evidence = "none"

    selected = best or best_attempt
    result = {
        "joint_positions": None if best is None else best.q.copy(),
        "converged": best is not None,
        "status": status,
        "position_error_m": None if best is None else best.position_error,
        "orientation_error_rad": None if best is None else best.orientation_error,
        "iterations": 0 if selected is None else selected.iteration,
        "candidate_count": len(kept),
        "alternatives": alternatives,
        "best_attempt_joint_positions": None if best_attempt is None else best_attempt.q.copy(),
        "best_attempt_position_error_m": None if best_attempt is None else best_attempt.position_error,
        "best_attempt_orientation_error_rad": None if best_attempt is None else best_attempt.orientation_error,
        "position_reachable": position_reachable,
        "pose_reachable": pose_reachable,
        "reachability_evidence": evidence,
        "seed_status_counts": seed_counts,
        "final_damping": None if selected is None else selected.damping,
        "budget_exhausted": bool(budget_exhausted),
        "redundancy_optimized": False,
        "stall_reason": stall_reason if status == STATUS_SINGULAR_STALL else None,
    }
    result.update(diagnostic_payload)
    if return_candidates:
        result["_deduped_candidates"] = kept
    return result


def _converged(mode: str, position_error: float, orientation_error: float,
               position_tolerance: float, orientation_tolerance: float) -> bool:
    if position_error > position_tolerance:
        return False
    return mode == "position" or orientation_error <= orientation_tolerance


def _geometric_jacobian(q: np.ndarray, model: RobotModel) -> np.ndarray:
    T_ee, origins, axes = _fk_internal(q, model)
    p_e = T_ee[:3, 3]
    J = np.zeros((6, model.dof))
    for i, joint in enumerate(model.joints):
        z = axes[i]
        p = origins[i]
        if joint.joint_type == JointType.REVOLUTE:
            J[:3, i] = np.cross(z, p_e - p)
            J[3:, i] = z
        else:
            J[:3, i] = z
    return J


def _stall_reason(q: np.ndarray, model: RobotModel, J_z: np.ndarray | None) -> str:
    if J_z is not None:
        try:
            U, s, Vt, rank, _ = _svd_rank(J_z)
            if rank == 0 or (s.size and float(s[-1] / s[0]) < SIGMA_THR):
                return "near_singular"
        except Exception:
            pass
    return "no_progress"


def _diagnose(candidate: _Candidate | None, target_position: np.ndarray,
              target_quat: np.ndarray, model: RobotModel, mode: str,
              position_tolerance: float, orientation_tolerance: float,
              task_weights: Any, joint_weights: Any, scales: np.ndarray,
              characteristic_length_m: Any, large_rotation_correction: bool,
              *, is_solution: bool) -> dict[str, Any]:
    if candidate is None:
        return {
            "diagnostic_configuration": None,
            "diagnostic_scale_available": None,
            "condition_number": None,
            "singular_at_solution": None,
            "primary_task_full_row_rank": None,
            "primary_task_exact": None,
            "least_squares_projection_preserved": None,
            "null_space_dimension": None,
            "rank_z": None,
            "sigma_min_z": None,
            "sigma_ratio_z": None,
            "near_singular": None,
        }
    q = candidate.q
    T_ee, _, _ = _fk_internal(q, model)
    e_p, e_o, _, _ = _target_errors(target_position, target_quat, T_ee)
    J_geom = _geometric_jacobian(q, model)
    J_ik, _, _ = _mode_jacobian(mode, J_geom, e_o, large_rotation_correction)
    e = _mode_error(mode, e_p, e_o)
    _, _, _, J_z, b = _weighted_system(
        J_ik, e, mode, model, position_tolerance, orientation_tolerance,
        task_weights, joint_weights, scales)
    U, s, Vt, rank, _ = _svd_rank(J_z)
    m = 3 if mode == "position" else 6
    r_primary = b - U @ (U.T @ b)
    exact = bool(np.linalg.norm(r_primary) <= 1e-9 * max(1.0, np.linalg.norm(b)))
    length, scale_available = _characteristic_length(model, characteristic_length_m)
    if scale_available:
        T_x = np.diag([1.0 / length, 1.0 / length, 1.0 / length, 1.0, 1.0, 1.0])
        J_s = T_x @ J_geom @ np.diag(scales)
        sv = np.linalg.svd(J_s, compute_uv=False)
        rank_tol = max(RANK_ABS_TOL, RANK_REL_TOL * float(sv[0]))
        rank_s = int(np.count_nonzero(sv > rank_tol))
        r_svd = min(6, model.dof)
        singular = bool(rank_s < r_svd)
        condition = (float(sv[0] / sv[r_svd - 1])
                     if rank_s == r_svd and sv[r_svd - 1] > 0 else None)
    else:
        singular = None
        condition = None
    sigma_min = float(s[-1]) if s.size else None
    sigma_ratio = (float(s[-1] / s[0]) if s.size and s[0] > 0 else None)
    return {
        "diagnostic_configuration": ("solution" if is_solution else "best_attempt") if candidate is not None else None,
        "diagnostic_scale_available": scale_available,
        "condition_number": condition,
        "singular_at_solution": singular,
        "primary_task_full_row_rank": bool(rank == m),
        "primary_task_exact": exact,
        "least_squares_projection_preserved": True,
        "null_space_dimension": int(model.dof - rank),
        "rank_z": int(rank),
        "sigma_min_z": sigma_min,
        "sigma_ratio_z": sigma_ratio,
        "near_singular": bool(rank == 0 or (sigma_ratio is not None and sigma_ratio < SIGMA_THR)),
    }


IK_3D_EXTENSION_KEYS = (
    "fixed_joints",
    "joint_bounds",
    "constraint_stages",
    "reference_q",
    "candidate_ranking",
)


def _classify_ik_failure_reason(status: str, *, has_constraints: bool, budget_exhausted: bool) -> str | None:
    if status == STATUS_CONVERGED:
        return None
    if status == STATUS_GEOMETRIC:
        return "geometrically_unreachable"
    if status == STATUS_TIMEOUT or budget_exhausted:
        return "budget_exhausted"
    if has_constraints:
        return "no_solution_under_constraints"
    return "numerical_not_converged"


def _missing_residual_reason(status: str, *, has_constraints: bool, budget_exhausted: bool) -> str | None:
    if status == STATUS_CONVERGED:
        return None
    if status == STATUS_GEOMETRIC:
        return "geometrically_unreachable"
    if status == STATUS_TIMEOUT or budget_exhausted:
        return "timeout_no_converged_solution"
    if has_constraints:
        return "no_converged_solution_under_constraints"
    return "numerical_not_converged"


def _iterations_meaning(res: dict[str, Any]) -> str:
    if res.get("converged"):
        return "selected_solution_seed_iteration"
    if res.get("best_attempt_joint_positions") is not None:
        return "selected_best_attempt_seed_iteration"
    return "not_evaluated"


def _count_seeds_started(res: dict[str, Any]) -> int:
    counts = res.get("seed_status_counts") or {}
    return int(sum(int(v) for v in counts.values()))


def _common_ik_diagnostics_report(
    res: dict[str, Any],
    *,
    seeds_planned: int,
    has_constraints: bool,
    budget_exhausted: bool,
) -> dict[str, Any]:
    return {
        "solver_random_seed": RANDOM_SEED,
        "seeds_planned": int(seeds_planned),
        "seeds_started": _count_seeds_started(res),
        "iterations_meaning": _iterations_meaning(res),
        "converged_candidates_preserved": int(res.get("candidate_count") or 0),
        "missing_residual_reason": _missing_residual_reason(
            str(res.get("status")),
            has_constraints=has_constraints,
            budget_exhausted=budget_exhausted,
        ),
        "best_attempt_diagnostic_only": bool(
            not res.get("converged") and res.get("best_attempt_joint_positions") is not None
        ),
    }


def inverse_kinematics_3d_with_report(
    target_pose: Pose,
    model: RobotModel,
    **params: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """position / full-pose 加权 DLS IK，返回 (V9.2 31键输出, 约束与阶段诊断报告)。"""
    from .constraints_3d import (
        FIXED_TOL,
        joint_displacement_report,
        rank_and_select_candidates,
        resolve_ranking,
        resolve_reference_q,
        resolve_stages,
    )

    require_serial_chain(model)
    mode = str(params.get("mode", "position"))
    if mode not in ("position", "full_pose"):
        raise ValidationError("mode 只能为 position 或 full_pose", mode=mode)
    position_tolerance = _validate_scalar(
        params.get("position_tolerance", DEFAULT_POSITION_TOLERANCE), "position_tolerance")
    orientation_tolerance = _validate_scalar(
        params.get("orientation_tolerance", DEFAULT_ORIENTATION_TOLERANCE), "orientation_tolerance")
    max_iterations = int(params.get("max_iterations", DEFAULT_MAX_ITERATIONS))
    if max_iterations < 1:
        raise ValidationError("max_iterations 必须 >= 1")
    damping = _validate_scalar(params.get("damping", DEFAULT_DAMPING), "damping")
    random_starts = int(params.get("random_starts", DEFAULT_RANDOM_STARTS))
    if random_starts < 0:
        raise ValidationError("random_starts 必须 >= 0")
    include_alternatives = bool(params.get("include_alternatives", False))
    max_solutions = int(params.get("max_solutions", 3))
    if not 1 <= max_solutions <= 10:
        raise ValidationError("max_solutions 必须在 1..10")
    timeout_s = params.get("timeout_s")
    if timeout_s is not None:
        timeout_s = _validate_scalar(timeout_s, "timeout_s")
    clock = params.get("_clock", time.perf_counter)

    has_extensions = any(params.get(k) is not None for k in IK_3D_EXTENSION_KEYS)
    if not has_extensions:
        wall_t0 = time.perf_counter()
        res = _solve_ik_internal(
            target_pose, model, mode=mode,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            max_iterations=max_iterations,
            damping=damping,
            random_starts=random_starts,
            task_weights=params.get("task_weights"),
            joint_weights=params.get("joint_weights"),
            joint_scales=params.get("joint_scales"),
            seed_q=params.get("seed_q"),
            include_alternatives=include_alternatives,
            max_solutions=max_solutions,
            large_rotation_correction=bool(params.get("large_rotation_correction", False)),
            characteristic_length_m=params.get("characteristic_length_m"),
            clock=clock,
            timeout_s=timeout_s,
        )
        elapsed_s = float(time.perf_counter() - wall_t0)
        ref_q = None if params.get("seed_q") is None else np.asarray(params["seed_q"], dtype=float)
        seeds_planned = 1 + (1 if ref_q is not None else 0) + int(random_starts)
        seeds_started = _count_seeds_started(res)
        common_diag = _common_ik_diagnostics_report(
            res,
            seeds_planned=seeds_planned,
            has_constraints=False,
            budget_exhausted=bool(res["budget_exhausted"]),
        )
        report = {
            "constraints_active": False,
            "reference_source": "seed_q" if ref_q is not None else "none",
            "stage_used": "default",
            "stages_attempted": [{
                "name": "default",
                "status": res["status"],
                "converged": bool(res["converged"]),
                "candidate_count": int(res["candidate_count"]),
                "elapsed_s": round(elapsed_s, 4),
                "budget_exhausted": bool(res["budget_exhausted"]),
                "failure_reason": _classify_ik_failure_reason(
                    res["status"], has_constraints=False, budget_exhausted=bool(res["budget_exhausted"])
                ),
                "seeds_planned": seeds_planned,
                "seeds_started": seeds_started,
            }],
            "failure_reason": _classify_ik_failure_reason(
                res["status"], has_constraints=False, budget_exhausted=bool(res["budget_exhausted"])
            ),
            "fixed_joints_verified": True,
            "max_fixed_joint_drift": 0.0,
            "ranking_rule": "legacy_pose_cost",
            "displacement_summary": joint_displacement_report(res["joint_positions"], ref_q, model)
            if (res["converged"] and ref_q is not None) else {},
            "elapsed_s": round(elapsed_s, 4),
            **common_diag,
        }
        return res, report

    # ---- Constrained / Staged / Ranked path ----
    target_quat = validate_target_pose(target_pose, model)
    target_position = np.asarray(target_pose.position, dtype=float)
    scales = _joint_scales(params.get("joint_scales"), model)
    mode_dim = 3 if mode == "position" else 6
    _spd_matrix(params.get("task_weights"), mode_dim, "task_weights")
    _spd_matrix(params.get("joint_weights"), model.dof, "joint_weights")
    resolved_char_len = _characteristic_length(model, params.get("characteristic_length_m"))[0]
    seed_q = params.get("seed_q")
    if seed_q is not None:
        as_vector(seed_q, "seed_q", length=model.dof)

    ref_q, ref_source = resolve_reference_q(params.get("reference_q"), seed_q, model)
    stages = resolve_stages(
        fixed_joints=params.get("fixed_joints"),
        joint_bounds=params.get("joint_bounds"),
        constraint_stages=params.get("constraint_stages"),
        model=model,
        ref_q=ref_q,
    )
    all_constrained_names = list(dict.fromkeys(
        name for st in stages for name in st.constrained_names
    ))
    ranking = resolve_ranking(
        params.get("candidate_ranking"),
        model=model,
        joint_scales=None if params.get("joint_scales") is None else scales,
        default_priority_names=all_constrained_names,
        has_constraints_or_ref=bool(all_constrained_names or ref_q is not None),
    )

    # Geometric upper-bound check on full model BEFORE starting the shared timer
    bound = geometric_bound_m(model)
    distance = float(np.linalg.norm(target_position))
    if distance > bound + position_tolerance + GEOMETRIC_NUM_MARGIN:
        geo_res = _solve_ik_internal(
            target_pose, model, mode=mode,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            max_iterations=max_iterations,
            damping=damping,
            random_starts=0,
            task_weights=params.get("task_weights"),
            joint_weights=params.get("joint_weights"),
            joint_scales=params.get("joint_scales"),
            seed_q=seed_q,
            include_alternatives=include_alternatives,
            max_solutions=max_solutions,
            large_rotation_correction=bool(params.get("large_rotation_correction", False)),
            characteristic_length_m=params.get("characteristic_length_m"),
            clock=clock,
            timeout_s=timeout_s,
        )
        geo_report = {
            "constraints_active": bool(all_constrained_names),
            "reference_source": ref_source,
            "stage_used": None,
            "stages_attempted": [],
            "failure_reason": "geometrically_unreachable",
            "fixed_joints_verified": True,
            "max_fixed_joint_drift": 0.0,
            "ranking_rule": ranking.rule_name,
            "displacement_summary": {},
            "elapsed_s": 0.0,
            **_common_ik_diagnostics_report(
                geo_res,
                seeds_planned=0,
                has_constraints=bool(all_constrained_names),
                budget_exhausted=False,
            ),
        }
        return geo_res, geo_report

    t0 = clock()
    global_deadline = None if timeout_s is None else t0 + timeout_s
    stages_attempted: list[dict[str, Any]] = []
    winning_stage = None
    winning_result: dict[str, Any] | None = None
    winning_candidates: list[Any] = []
    fallback_result: dict[str, Any] | None = None
    fallback_stage = None
    global_budget_exhausted = False
    large_rot = bool(params.get("large_rotation_correction", False))

    total_seeds_planned = 0
    total_seeds_started = 0
    for stage in stages:
        now = clock()
        stage_rand_starts = random_starts if stage.random_starts is None else stage.random_starts
        stage_seed = seed_q if seed_q is not None else ref_q
        stage_seeds_planned = 1 + (1 if stage_seed is not None else 0) + int(stage_rand_starts)
        total_seeds_planned += stage_seeds_planned
        if global_deadline is not None and now >= global_deadline:
            global_budget_exhausted = True
            stages_attempted.append({
                "name": stage.name,
                "status": STATUS_TIMEOUT,
                "converged": False,
                "candidate_count": 0,
                "elapsed_s": 0.0,
                "budget_exhausted": True,
                "failure_reason": "budget_exhausted",
                "fixed_joints": dict(stage.fixed_joints),
                "best_attempt_position_error_m": None,
                "best_attempt_orientation_error_rad": None,
                "seeds_planned": stage_seeds_planned,
                "seeds_started": 0,
            })
            break

        stage_deadline = global_deadline
        if stage.timeout_s is not None:
            local_dl = now + stage.timeout_s
            stage_deadline = local_dl if global_deadline is None else min(global_deadline, local_dl)

        stage_t0 = now
        stage_res = _solve_ik_internal(
            target_pose, model, mode=mode,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            max_iterations=max_iterations if stage.max_iterations is None else stage.max_iterations,
            damping=damping,
            random_starts=stage_rand_starts,
            task_weights=params.get("task_weights"),
            joint_weights=params.get("joint_weights"),
            joint_scales=params.get("joint_scales"),
            seed_q=stage_seed,
            include_alternatives=include_alternatives,
            max_solutions=max_solutions,
            large_rotation_correction=large_rot,
            characteristic_length_m=resolved_char_len,
            deadline=stage_deadline,
            global_deadline=global_deadline,
            clock=clock,
            prevalidated=True,
            active_lower=stage.lower,
            active_upper=stage.upper,
            return_candidates=True,
        )
        stage_elapsed = float(clock() - stage_t0)
        kept = stage_res.pop("_deduped_candidates", [])
        if stage_res.get("budget_exhausted"):
            global_budget_exhausted = True
        stage_seeds_started = _count_seeds_started(stage_res)
        total_seeds_started += stage_seeds_started

        stage_has_hard = bool(stage.fixed_joints or stage.constrained_names)
        stage_fail_reason = _classify_ik_failure_reason(
            stage_res["status"],
            has_constraints=stage_has_hard,
            budget_exhausted=bool(stage_res.get("budget_exhausted")),
        )
        stages_attempted.append({
            "name": stage.name,
            "status": stage_res["status"],
            "converged": bool(stage_res["converged"]),
            "candidate_count": len(kept),
            "elapsed_s": round(stage_elapsed, 4),
            "budget_exhausted": bool(stage_res.get("budget_exhausted")),
            "failure_reason": stage_fail_reason,
            "fixed_joints": dict(stage.fixed_joints),
            "best_attempt_position_error_m": stage_res["best_attempt_position_error_m"],
            "best_attempt_orientation_error_rad": stage_res["best_attempt_orientation_error_rad"],
            "seeds_planned": stage_seeds_planned,
            "seeds_started": stage_seeds_started,
        })

        if kept:
            if winning_stage is None:
                winning_stage = stage
                winning_result = stage_res
                winning_candidates = list(kept)
            else:
                winning_candidates = _deduplicate(winning_candidates + list(kept), scales)
            if stage.stop_on_converged:
                break
        else:
            if fallback_result is None:
                fallback_result = stage_res
                fallback_stage = stage
            else:
                # Keep the stage with lower best_attempt position error for reporting
                cur_err = stage_res.get("best_attempt_position_error_m")
                prev_err = fallback_result.get("best_attempt_position_error_m")
                if cur_err is not None and (prev_err is None or cur_err < prev_err):
                    fallback_result = stage_res
                    fallback_stage = stage

    total_elapsed = float(clock() - t0)
    if winning_result is not None and winning_stage is not None and winning_candidates:
        final_res = dict(winning_result)
        if ranking.enabled:
            best_cand, alternatives, _ = rank_and_select_candidates(
                winning_candidates,
                model=model,
                mode=mode,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                ref_q=ref_q,
                ranking=ranking,
                stage_lower=winning_stage.lower,
                stage_upper=winning_stage.upper,
                include_alternatives=include_alternatives,
                max_solutions=max_solutions,
            )
            if best_cand is not None:
                diag_payload = _diagnose(
                    best_cand, target_position, target_quat, model, mode,
                    position_tolerance, orientation_tolerance,
                    params.get("task_weights"), params.get("joint_weights"),
                    scales, resolved_char_len, large_rot, is_solution=True,
                )
                final_res.update(diag_payload)
                final_res["joint_positions"] = best_cand.q.copy()
                final_res["position_error_m"] = best_cand.position_error
                final_res["orientation_error_rad"] = best_cand.orientation_error
                final_res["iterations"] = best_cand.iteration
                final_res["final_damping"] = best_cand.damping
                final_res["candidate_count"] = len(winning_candidates)
                final_res["alternatives"] = alternatives

        # Verify zero drift on fixed joints of winning stage
        max_drift = 0.0
        name_to_idx = {n: i for i, n in enumerate(model.joint_names)}
        q_sol = final_res["joint_positions"]
        for jname, fval in winning_stage.fixed_joints.items():
            idx = name_to_idx[jname]
            max_drift = max(max_drift, abs(float(q_sol[idx]) - fval))
        fixed_ok = bool(max_drift <= 1e-12)
        final_res["budget_exhausted"] = bool(global_budget_exhausted)

        report_joints = [model.joint_names[i] for i in ranking.priority_indices] or None
        win_diag = _common_ik_diagnostics_report(
            final_res,
            seeds_planned=total_seeds_planned,
            has_constraints=bool(all_constrained_names or winning_stage.fixed_joints),
            budget_exhausted=bool(global_budget_exhausted),
        )
        win_diag["seeds_started"] = int(total_seeds_started)
        report = {
            "constraints_active": bool(all_constrained_names or winning_stage.fixed_joints),
            "reference_source": ref_source,
            "stage_used": winning_stage.name,
            "stages_attempted": stages_attempted,
            "failure_reason": None,
            "fixed_joints_verified": fixed_ok,
            "max_fixed_joint_drift": float(max_drift),
            "ranking_rule": ranking.rule_name,
            "displacement_summary": joint_displacement_report(q_sol, ref_q, model, report_joints),
            "elapsed_s": round(total_elapsed, 4),
            **win_diag,
        }
        return final_res, report

    # No stage converged: NEVER promote best_attempt to joint_positions
    assert fallback_result is not None
    final_res = dict(fallback_result)
    final_res["joint_positions"] = None
    final_res["converged"] = False
    final_res["budget_exhausted"] = bool(global_budget_exhausted)
    if global_budget_exhausted and final_res["status"] != STATUS_GEOMETRIC:
        final_res["status"] = STATUS_TIMEOUT
    fail_reason = _classify_ik_failure_reason(
        final_res["status"],
        has_constraints=bool(all_constrained_names),
        budget_exhausted=bool(global_budget_exhausted),
    )
    fail_diag = _common_ik_diagnostics_report(
        final_res,
        seeds_planned=total_seeds_planned,
        has_constraints=bool(all_constrained_names),
        budget_exhausted=bool(global_budget_exhausted),
    )
    fail_diag["seeds_started"] = int(total_seeds_started)
    report = {
        "constraints_active": bool(all_constrained_names),
        "reference_source": ref_source,
        "stage_used": None if fallback_stage is None else fallback_stage.name,
        "stages_attempted": stages_attempted,
        "failure_reason": fail_reason,
        "fixed_joints_verified": True,
        "max_fixed_joint_drift": 0.0,
        "ranking_rule": ranking.rule_name,
        "displacement_summary": {},
        "elapsed_s": round(total_elapsed, 4),
        **fail_diag,
    }
    return final_res, report


def inverse_kinematics_3d(target_pose: Pose, model: RobotModel, **params: Any) -> dict[str, Any]:
    """position / full-pose 加权 DLS IK，返回 V9.2 §5.2 的完整键集合。"""
    result, _ = inverse_kinematics_3d_with_report(target_pose, model, **params)
    return result


def _position_task_weights(value: Any):
    """Reachability 的 6 维权重取位置 3×3 块；其它形状交给 core 校验。"""
    if value is None:
        return None
    array = as_finite_array(value, "task_weights")
    if array.shape == (6,):
        return array[:3]
    if array.shape == (6, 6):
        return array[:3, :3]
    return array


def check_reachability_3d(target_pose: Pose, model: RobotModel, **params: Any) -> dict[str, Any]:
    """两次独立 IK（position、full_pose）并汇总 V9.2 §5.4 的 25 个输出键。"""
    require_serial_chain(model)
    target_quat = validate_target_pose(target_pose, model)
    position_tolerance = _validate_scalar(
        params.get("position_tolerance", DEFAULT_POSITION_TOLERANCE), "position_tolerance")
    orientation_tolerance = _validate_scalar(
        params.get("orientation_tolerance", DEFAULT_ORIENTATION_TOLERANCE), "orientation_tolerance")
    timeout_s = params.get("timeout_s")
    if timeout_s is not None:
        timeout_s = _validate_scalar(timeout_s, "timeout_s")
    position_timeout_s = params.get("position_timeout_s")
    if position_timeout_s is not None:
        position_timeout_s = _validate_scalar(position_timeout_s, "position_timeout_s")
    clock = params.get("_clock", time.perf_counter)
    max_iterations = int(params.get("max_iterations", DEFAULT_MAX_ITERATIONS))
    if max_iterations < 1:
        raise ValidationError("max_iterations 必须 >= 1")
    random_starts = int(params.get("random_starts", DEFAULT_RANDOM_STARTS))
    if random_starts < 0:
        raise ValidationError("random_starts 必须 >= 0")
    damping = _validate_scalar(params.get("damping", DEFAULT_DAMPING), "damping")
    # 输入参数校验在共享几何检查与计时之前完成。
    _spd_matrix(params.get("task_weights"), 6, "task_weights")
    _spd_matrix(params.get("joint_weights"), model.dof, "joint_weights")
    _joint_scales(params.get("joint_scales"), model)
    resolved_characteristic_length = _characteristic_length(
        model, params.get("characteristic_length_m"))[0]

    bound = geometric_bound_m(model)
    distance = float(np.linalg.norm(target_pose.position))
    if distance > bound + position_tolerance + GEOMETRIC_NUM_MARGIN:
        payload = {
            "position_ik_status": STATUS_GEOMETRIC,
            "pose_ik_status": STATUS_GEOMETRIC,
            "position_ik_attempted": False,
            "pose_ik_attempted": False,
            "position_reachable": False,
            "pose_reachable": False,
            "position_reachability_evidence": "position_workspace_upper_bound",
            "pose_reachability_evidence": "position_workspace_upper_bound",
            "position_ik_joint_positions": None,
            "position_ik_position_error_m": None,
            "position_ik_best_attempt_joint_positions": None,
            "position_ik_best_attempt_position_error_m": None,
            "pose_ik_joint_positions": None,
            "pose_ik_position_error_m": None,
            "pose_ik_orientation_error_rad": None,
            "pose_ik_best_attempt_joint_positions": None,
            "pose_ik_best_attempt_position_error_m": None,
            "pose_ik_best_attempt_orientation_error_rad": None,
            "geometric_bound_ok": False,
            "geometric_bound_m": bound,
            "geometric_distance_m": distance,
            "position_ik_seed_status_counts": {},
            "pose_ik_seed_status_counts": {},
            "elapsed_s": 0.0,
            "budget_exhausted": False,
        }
        return payload

    # 共享全局计时起点：参数校验与几何检查之后；两个分支共用同一个绝对 deadline。
    start = clock()
    global_deadline = None if timeout_s is None else start + timeout_s
    if position_timeout_s is not None:
        position_deadline = start + position_timeout_s
        if global_deadline is not None:
            position_deadline = min(position_deadline, global_deadline)
    elif global_deadline is not None:
        position_deadline = start + timeout_s / 2.0
    else:
        position_deadline = None
    position_result = None
    position_attempted = False
    if position_deadline is None or clock() < position_deadline:
        position_attempted = True
        position_result = _solve_ik_internal(
            target_pose, model, mode="position",
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            max_iterations=max_iterations,
            damping=damping,
            random_starts=random_starts,
            task_weights=_position_task_weights(params.get("task_weights")),
            joint_weights=params.get("joint_weights"),
            joint_scales=params.get("joint_scales"),
            seed_q=None, include_alternatives=False, max_solutions=1,
            large_rotation_correction=False,
            characteristic_length_m=resolved_characteristic_length,
            deadline=position_deadline, global_deadline=global_deadline, clock=clock,
            prevalidated=True)
    position_global_hit = bool(
        position_result and position_result.get("budget_exhausted")
        and global_deadline is not None and clock() >= global_deadline)
    pose_result = None
    pose_attempted = False
    if global_deadline is None or clock() < global_deadline:
        pose_attempted = True
        pose_result = _solve_ik_internal(
            target_pose, model, mode="full_pose",
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            max_iterations=max_iterations,
            damping=damping,
            random_starts=random_starts,
            task_weights=params.get("task_weights"),
            joint_weights=params.get("joint_weights"),
            joint_scales=params.get("joint_scales"),
            seed_q=None, include_alternatives=False, max_solutions=1,
            large_rotation_correction=bool(params.get("large_rotation_correction", False)),
            characteristic_length_m=resolved_characteristic_length,
            deadline=global_deadline, global_deadline=global_deadline, clock=clock,
            prevalidated=True)
    pose_global_hit = bool(
        pose_result and pose_result.get("budget_exhausted")
        and global_deadline is not None and clock() >= global_deadline)
    budget_exhausted = bool(
        position_global_hit or pose_global_hit
        or (position_deadline is not None and global_deadline is not None
            and position_deadline >= global_deadline and not position_attempted)
        or (global_deadline is not None and not pose_attempted))

    position_ok = bool(position_result and position_result["status"] == STATUS_CONVERGED)
    pose_ok = bool(pose_result and pose_result["status"] == STATUS_CONVERGED)
    if position_ok:
        position_reachable = True
        position_evidence = "position_ik_solution"
    elif pose_ok:
        position_reachable = True
        position_evidence = "full_pose_ik_solution"
    else:
        position_reachable = None
        position_evidence = "none"
    pose_reachable = True if pose_ok else (None if pose_attempted else None)
    pose_evidence = "pose_ik_solution" if pose_ok else "none"
    if not pose_attempted and not pose_ok:
        pose_reachable = None
        pose_evidence = "none"

    def _get(result, key):
        return None if result is None else result.get(key)

    payload = {
        "position_ik_status": None if not position_attempted else position_result["status"],
        "pose_ik_status": None if not pose_attempted else pose_result["status"],
        "position_ik_attempted": position_attempted,
        "pose_ik_attempted": pose_attempted,
        "position_reachable": position_reachable,
        "pose_reachable": pose_reachable,
        "position_reachability_evidence": position_evidence,
        "pose_reachability_evidence": pose_evidence,
        "position_ik_joint_positions": _get(position_result, "joint_positions"),
        "position_ik_position_error_m": _get(position_result, "position_error_m"),
        "position_ik_best_attempt_joint_positions": _get(position_result, "best_attempt_joint_positions"),
        "position_ik_best_attempt_position_error_m": _get(position_result, "best_attempt_position_error_m"),
        "pose_ik_joint_positions": _get(pose_result, "joint_positions"),
        "pose_ik_position_error_m": _get(pose_result, "position_error_m"),
        "pose_ik_orientation_error_rad": _get(pose_result, "orientation_error_rad"),
        "pose_ik_best_attempt_joint_positions": _get(pose_result, "best_attempt_joint_positions"),
        "pose_ik_best_attempt_position_error_m": _get(pose_result, "best_attempt_position_error_m"),
        "pose_ik_best_attempt_orientation_error_rad": _get(pose_result, "best_attempt_orientation_error_rad"),
        "geometric_bound_ok": distance <= bound + position_tolerance + GEOMETRIC_NUM_MARGIN,
        "geometric_bound_m": bound,
        "geometric_distance_m": distance,
        "position_ik_seed_status_counts": {} if position_result is None else position_result["seed_status_counts"],
        "pose_ik_seed_status_counts": {} if pose_result is None else pose_result["seed_status_counts"],
        "elapsed_s": clock() - start,
        "budget_exhausted": budget_exhausted,
    }
    return payload
