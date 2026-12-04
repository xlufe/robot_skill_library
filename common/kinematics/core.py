"""common.kinematics.core — 基于 NumPy 的通用串联旋转关节运动学。

模型约定：planar_revolute — 每个关节绕基座 z 轴旋转，连杆沿局部 x 轴，
适用于桌面机械臂操作。函数接受显式 RobotModel，不假设具体机械臂结构。

IK 能力声明（position-only IK）：
- 仅求解 XY 平面末端位置，不支持 Z 高度与末端姿态。
- 非零 Z、非恒等姿态、frame_id 不匹配均明确拒绝，不静默投影后谎报完整位姿成功。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from core.exceptions import ValidationError, ConfigurationError
from core.types import Pose, RobotModel

MODEL_BASE_FRAME = "base"
Z_TOLERANCE = 1e-6
ORIENTATION_TOLERANCE = 1e-6


@dataclass
class IKResult:
    """IK 求解结果，区分成功、不可达、不支持。"""
    joint_positions: np.ndarray
    converged: bool
    error_m: float
    status: str  # ok | unreachable | unsupported | timeout
    reason: str = ""

    @property
    def success(self) -> bool:
        return self.status == "ok" and self.converged


def _validate_model(model: RobotModel) -> None:
    """求解前校验模型，避免对无效模型静默求解。"""
    if model.kinematics_type != "planar_revolute":
        raise ConfigurationError(
            "不支持的运动学模型", kinematics_type=model.kinematics_type,
            supported="planar_revolute",
        )
    if not (np.all(np.isfinite(model.link_lengths)) and np.all(model.link_lengths > 0)):
        raise ConfigurationError("连杆长度必须为正且有限")
    if not (np.all(np.isfinite(model.joint_lower)) and np.all(np.isfinite(model.joint_upper))):
        raise ConfigurationError("关节限位必须为有限值")
    if np.any(model.joint_lower > model.joint_upper):
        raise ConfigurationError("关节下限大于上限")


def validate_position_only_target(target_pose: Pose, model: RobotModel) -> None:
    """校验目标是否在 position-only IK 支持范围内，否则明确拒绝。"""
    _validate_model(model)
    if target_pose.frame_id not in (MODEL_BASE_FRAME, "world"):
        raise ConfigurationError(
            "目标位姿坐标系与模型基座不一致，拒绝混用",
            target_frame=target_pose.frame_id,
            supported=(MODEL_BASE_FRAME, "world"),
        )
    pos = np.asarray(target_pose.position, dtype=float)
    if pos.shape != (3,) or not np.all(np.isfinite(pos)) or not np.isfinite(target_pose.timestamp):
        raise ValidationError("目标位置必须为有限三维向量，时间戳必须有限")
    if abs(pos[2]) > Z_TOLERANCE:
        raise ConfigurationError(
            "当前模型为 position-only IK，不支持非零 Z 目标高度",
            target_z=float(pos[2]), supported="仅 XY 平面位置 (z=0)",
        )
    q = np.asarray(target_pose.orientation, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValidationError("目标姿态必须为有限四元数")
    if not (abs(q[0]) <= ORIENTATION_TOLERANCE and abs(q[1]) <= ORIENTATION_TOLERANCE
            and abs(q[2]) <= ORIENTATION_TOLERANCE
            and abs(abs(q[3]) - 1.0) <= ORIENTATION_TOLERANCE):
        raise ConfigurationError(
            "当前模型为 position-only IK，不支持末端姿态约束",
            orientation=q.tolist(),
        )


def _joint_frames(q: np.ndarray, model: RobotModel) -> list[tuple[np.ndarray, np.ndarray]]:
    """返回每个关节原点的 (x轴方向, 原点位置)。"""
    q = np.asarray(q, dtype=float)
    if q.shape != (model.dof,):
        raise ValidationError("关节向量长度与模型 dof 不一致", expected=model.dof, actual=q.shape)
    if not np.all(np.isfinite(q)):
        raise ValidationError("关节向量必须为有限值")
    frames = []
    angle = 0.0
    pos = np.zeros(3)
    for i in range(model.dof):
        angle = angle + q[i]
        direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        frames.append((direction.copy(), pos.copy()))
        pos = pos + model.link_lengths[i] * direction
    return frames


def forward_kinematics(q: np.ndarray, model: RobotModel) -> Pose:
    """正运动学：关节角 → 末端位姿（米 / 弧度）。"""
    _validate_model(model)
    frames = _joint_frames(q, model)
    if not frames:
        return Pose.identity(model.name)
    direction = frames[-1][0]
    end_pos = frames[-1][1] + model.link_lengths[-1] * direction
    angle = float(np.sum(np.asarray(q, dtype=float)))
    q_wxyz = np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)])
    return Pose(end_pos, q_wxyz, frame_id=MODEL_BASE_FRAME, valid=True)


def compute_jacobian(q: np.ndarray, model: RobotModel) -> np.ndarray:
    """末端位置雅可比 (3 x dof)，各关节绕 z 轴旋转。"""
    frames = _joint_frames(q, model)
    end_pos = frames[-1][1] + model.link_lengths[-1] * frames[-1][0]
    J = np.zeros((3, model.dof))
    for i, (_, joint_pos) in enumerate(frames):
        delta = end_pos - joint_pos
        J[0, i] = -delta[1]  # ω × (p_end - p_joint), ω=z
        J[1, i] = delta[0]
    return J


def inverse_kinematics(
    target_pose: Pose,
    model: RobotModel,
    seed_q: np.ndarray | None = None,
    position_tolerance: float = 1e-3,
    max_iterations: int = 300,
    damping: float = 1e-3,
    timeout_s: float | None = None,
    joint_limits: tuple[np.ndarray | None, np.ndarray | None] | None = None,
) -> IKResult:
    """数值逆解（position-only），返回 IKResult。

    数学正确的阻尼最小二乘：

        dq = (JᵀJ + λI)⁻¹ Jᵀ e

    e 为任务空间误差（XY 2 维），J 为 2×dof，dq 为 dof 维，支持任意 DOF。
    自适应阻尼 + 多起点规避奇异位形与局部极小；固定随机种子保证可复现。
    """
    validate_position_only_target(target_pose, model)

    if position_tolerance <= 0 or not np.isfinite(position_tolerance):
        raise ValidationError("position_tolerance 必须为正且有限")
    if damping <= 0 or not np.isfinite(damping):
        raise ValidationError("damping 必须为正且有限")
    if timeout_s is not None and (timeout_s <= 0 or not np.isfinite(timeout_s)):
        raise ValidationError("timeout_s 必须为正且有限")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0:
        raise ValidationError("max_iterations 必须为非负整数")

    target_xy = np.asarray(target_pose.position, dtype=float)[:2]
    dof = model.dof
    if joint_limits is not None and len(joint_limits) != 2:
        raise ValidationError("joint_limits 必须包含下限和上限，未指定的一侧可为 None")
    lower, upper = (None, None) if joint_limits is None else joint_limits
    lo, hi = model.effective_joint_limits(lower, upper)

    def clip(q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), lo, hi)

    def fk_xy(q: np.ndarray) -> np.ndarray:
        return forward_kinematics(q, model).position[:2]

    deadline = None if timeout_s is None else time.perf_counter() + timeout_s
    inner_tol = position_tolerance * 0.1

    def solve_from(start_q: np.ndarray) -> tuple[np.ndarray, bool, float, str]:
        q = clip(start_q)
        error = float(np.linalg.norm(target_xy - fk_xy(q)))
        lam = max(damping, 1e-2)
        converged = error <= inner_tol
        status = "ok"
        for _ in range(max_iterations):
            if deadline is not None and time.perf_counter() > deadline:
                return q, False, error, "timeout"
            if converged:
                break
            e = target_xy - fk_xy(q)
            J = compute_jacobian(q, model)[:2, :]  # 2×dof
            improved = False
            for _ in range(15):
                try:
                    # 正确的 DLS：solve(JᵀJ+λI, Jᵀe)
                    dq = np.linalg.solve(J.T @ J + lam * np.eye(dof), J.T @ e)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                for _ in range(10):
                    trial_q = clip(q + dq)
                    trial_error = float(np.linalg.norm(target_xy - fk_xy(trial_q)))
                    if trial_error < error:
                        q, error, improved = trial_q, trial_error, True
                        lam = max(lam * 0.3, 1e-6)
                        converged = error <= inner_tol
                        break
                    dq *= 0.5
                if improved:
                    break
                lam *= 10
            if not improved:
                break
        final_error = float(np.linalg.norm(target_xy - fk_xy(q)))
        status = "ok" if final_error <= position_tolerance else "unreachable"
        return q, final_error <= position_tolerance, final_error, status

    starts = [model.home_configuration]
    if seed_q is not None:
        starts.insert(0, np.asarray(seed_q, dtype=float))
    for start in starts:
        if np.shape(start) != (dof,) or not np.all(np.isfinite(start)):
            raise ValidationError("IK 初始关节向量必须与 dof 匹配且为有限值")
    rng = np.random.default_rng(7)
    low, high = np.clip(-np.pi, lo, hi), np.clip(np.pi, lo, hi)
    for _ in range(12):
        starts.append(rng.uniform(low, high))

    best_q, best_conv, best_err, best_status = solve_from(starts[0])
    for start in starts[1:]:
        if best_err <= position_tolerance:
            break
        if deadline is not None and time.perf_counter() > deadline:
            best_status = "timeout"
            break
        q, conv, err, status = solve_from(start)
        if err < best_err:
            best_q, best_conv, best_err, best_status = q, conv, err, status

    status = "ok" if best_err <= position_tolerance else best_status
    reason = "" if status == "ok" else (
        "目标超出工作空间" if status == "unreachable" else "求解超时"
    )
    return IKResult(
        joint_positions=best_q, converged=status == "ok",
        error_m=best_err, status=status, reason=reason,
    )


def check_joint_limits(q: np.ndarray, model: RobotModel) -> tuple[bool, np.ndarray]:
    """返回 (是否满足限位, 裁剪后的关节角)。"""
    q = np.asarray(q, dtype=float)
    clipped = model.clip_to_limits(q)
    return bool(np.allclose(clipped, q)), clipped


def check_reachability(target_pose: Pose, model: RobotModel, tolerance: float = 1e-3) -> IKResult:
    """可达性分析：尝试 position-only IK 并返回明确状态。"""
    return inverse_kinematics(
        target_pose, model, seed_q=model.home_configuration, position_tolerance=tolerance,
    )
