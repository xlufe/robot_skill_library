"""common.kinematics.core — 基于 NumPy 的通用串联旋转关节运动学。

模型约定（planar_revolute，平面转动关节串联臂；与 ROS 2 KDL 的 planar chain
等价，剥离了 3D 姿态自由度）：

- dof 个转动关节，关节 i 的转轴为基座 z 轴；
- 连杆 i 沿「当前累计角」方向延伸 ``link_lengths[i]`` 米；
- 关节角 q ∈ R^dof，单位 rad；末端位置单位 m；末端姿态为绕 z 轴的累计角。

记号（k 为关节下标）::

    θ_k     = Σ_{j=0..k} q_j                          （累计角）
    p_0     = [0, 0, 0]
    p_k     = Σ_{j=0..k-1} l_j · [cos θ_j, sin θ_j, 0]  （关节 k 原点）
    p_end   = Σ_{j=0..dof-1} l_j · [cos θ_j, sin θ_j, 0]
    R_end   = Rz(θ_{dof-1})

正运动学::

    FK(q) = ( p_end, quat_z(θ_{dof-1}) )

位置雅可比（绕 z 轴旋转，ω = ẑ）::

    J_i = ẑ × (p_end − p_i) = [ −(p_end − p_i)_y, (p_end − p_i)_x, 0 ]^T
    J   ∈ R^{3×dof}，其中 J[2, :] ≡ 0（平面运动无 z 方向线速度）

IK 能力声明（position-only IK）：
- 仅求解 XY 平面末端位置，不支持 Z 高度与末端姿态；
- 非零 Z、非恒等姿态、frame_id 不匹配均明确拒绝，不静默投影后谎报完整位姿成功；
- 采用阻尼最小二乘（DLS）+ 自适应阻尼 + 多起点，任意 DOF。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from core.exceptions import ValidationError, ConfigurationError
from core.types import Pose, RobotModel

from .._validation import as_vector

MODEL_BASE_FRAME = "base"
Z_TOLERANCE = 1e-6
ORIENTATION_TOLERANCE = 1e-6

DEFAULT_POSITION_TOLERANCE = 1e-3   # m
DEFAULT_DAMPING = 1e-2              # DLS 初始阻尼 λ
MIN_DAMPING = 1e-6
DEFAULT_MAX_ITERATIONS = 300
MAX_BACKTRACK_ATTEMPTS = 10
MAX_DAMPING_ATTEMPTS = 15
RANDOM_STARTS = 12
RANDOM_SEED = 7
LIMIT_TOLERANCE = 1e-9


@dataclass
class IKResult:
    """IK 求解结果，区分成功、不可达、不支持、超时。"""

    joint_positions: np.ndarray
    converged: bool
    error_m: float
    status: str  # ok | unreachable | timeout
    reason: str = ""

    @property
    def success(self) -> bool:
        return self.status == "ok" and self.converged


def _validate_model(model: RobotModel) -> None:
    """求解前校验模型，避免对无效模型静默求解。"""
    if not isinstance(model, RobotModel):
        raise ValidationError("model 必须为 RobotModel 实例", actual=type(model).__name__)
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


def _validate_model_for_limits(model: RobotModel) -> None:
    """限位技能接受 planar_revolute 与 serial_chain，其余几何技能仍只接受平面模型。"""
    if not isinstance(model, RobotModel):
        raise ValidationError("model 必须为 RobotModel 实例", actual=type(model).__name__)
    if model.kinematics_type not in ("planar_revolute", "serial_chain"):
        raise ConfigurationError(
            "不支持的运动学模型", kinematics_type=model.kinematics_type,
            supported=("planar_revolute", "serial_chain"),
        )
    if not (np.all(np.isfinite(model.joint_lower)) and np.all(np.isfinite(model.joint_upper))):
        raise ConfigurationError("关节限位必须为有限值")
    if np.any(model.joint_lower > model.joint_upper):
        raise ConfigurationError("关节下限大于上限")


def validate_position_only_target(target_pose: Pose, model: RobotModel) -> None:
    """校验目标是否在 position-only IK 支持范围内，否则明确拒绝。

    支持范围：
    - frame_id 为 "base"（模型基座）或 "world"（约定与 base 重合，见元数据）；
    - 位置为有限 (3,) 且 z ≈ 0（|z| <= 1e-6 m）；
    - 姿态为恒等四元数（|x|,|y|,|z| <= 1e-6 且 ||w|-1| <= 1e-6）。
    """
    _validate_model(model)
    if not isinstance(target_pose, Pose):
        raise ValidationError("target_pose 必须为 Pose 实例", actual=type(target_pose).__name__)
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
    """返回每个关节原点的 (x 轴方向, 原点位置)。

    关节 i 的方向为 θ_i = Σ_{k<=i} q_k，原点为 p_i（见模块 docstring）。
    """
    q = as_vector(q, "joint_positions", length=model.dof)
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    angle = 0.0
    pos = np.zeros(3)
    for i in range(model.dof):
        angle = angle + q[i]
        direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        frames.append((direction.copy(), pos.copy()))
        pos = pos + model.link_lengths[i] * direction
    return frames


def forward_kinematics(q: np.ndarray, model: RobotModel) -> Pose:
    """正运动学：关节角 → 末端位姿（米 / 弧度）。

    数学（见模块 docstring）::

        p_end = Σ_{j=0..dof-1} l_j · [cos θ_j, sin θ_j, 0]
        R_end = Rz(Σ_{j=0..dof-1} q_j)

    返回 ``Pose(position=p_end, orientation=quat_z(Σq), frame_id="base")``。
    输入 q 必须为 (dof,) 有限实数（rad）。
    """
    _validate_model(model)
    frames = _joint_frames(q, model)
    direction = frames[-1][0]
    end_pos = frames[-1][1] + model.link_lengths[-1] * direction
    total_angle = float(np.sum(np.asarray(q, dtype=float)))
    quaternion_xyzw = np.array([0.0, 0.0, np.sin(total_angle / 2.0), np.cos(total_angle / 2.0)])
    return Pose(end_pos, quaternion_xyzw, frame_id=MODEL_BASE_FRAME, valid=True)


def compute_jacobian(q: np.ndarray, model: RobotModel) -> np.ndarray:
    """末端位置雅可比 (3 × dof)。

    数学（关节绕 z 轴旋转，ω = ẑ）::

        J_i = ẑ × (p_end − p_i) = [ −(p_end − p_i)_y, (p_end − p_i)_x, 0 ]^T
        J   = [J_0, J_1, ..., J_{dof−1}] ∈ R^{3×dof}

    由于平面臂只产生 XY 位移，``J[2, :] ≡ 0``；本函数不返回角速度行，
    因此不是完整 6D 几何雅可比。
    """
    _validate_model(model)
    frames = _joint_frames(q, model)
    end_pos = frames[-1][1] + model.link_lengths[-1] * frames[-1][0]
    jacobian = np.zeros((3, model.dof))
    for i, (_, joint_pos) in enumerate(frames):
        delta = end_pos - joint_pos
        jacobian[0, i] = -delta[1]
        jacobian[1, i] = delta[0]
    return jacobian


def inverse_kinematics(
    target_pose: Pose,
    model: RobotModel,
    seed_q: np.ndarray | None = None,
    position_tolerance: float = DEFAULT_POSITION_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    damping: float = DEFAULT_DAMPING,
    timeout_s: float | None = None,
    joint_limits: tuple[np.ndarray | None, np.ndarray | None] | None = None,
) -> IKResult:
    """数值逆解（position-only），返回 IKResult。

    数学：阻尼最小二乘（Levenberg–Marquardt 形式）::

        e(q)  = p_target_xy − FK(q)_xy           （2 维任务空间误差）
        J     = ∂FK_xy/∂q ∈ R^{2×dof}
        Δq    = (JᵀJ + λI)^{-1} Jᵀ e
        q    ← clip(q + α·Δq, q_lower, q_upper)

    λ 自适应：求解失败或误差不下降时 λ←10λ；成功下降时 λ←max(0.3λ, 1e-6)。
    α 为回溯步长（10 次折半）。多起点：home、可选 seed_q、12 个固定种子随机
    样本（``np.random.default_rng(7)``），保证同一输入可复现。
    ``damping`` 是初始 λ，若小于 MIN_DAMPING(1e-6) 则被提升到 1e-6。

    参数校验：position_tolerance>0、damping>0、timeout_s>0（或 None）、
    max_iterations>=0、seed_q 形状 (dof,) 且有限。
    返回 status ∈ {ok, unreachable, timeout}。
    """
    validate_position_only_target(target_pose, model)

    if not np.isfinite(position_tolerance) or position_tolerance <= 0:
        raise ValidationError("position_tolerance 必须为正且有限", position_tolerance=position_tolerance)
    if not np.isfinite(damping) or damping <= 0:
        raise ValidationError("damping 必须为正且有限", damping=damping)
    if timeout_s is not None and (not np.isfinite(timeout_s) or timeout_s <= 0):
        raise ValidationError("timeout_s 必须为正且有限", timeout_s=timeout_s)
    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, (int, np.integer)) \
            or max_iterations < 0:
        raise ValidationError("max_iterations 必须为非负整数", max_iterations=max_iterations)
    if seed_q is not None:
        seed_q = as_vector(seed_q, "seed_q", length=model.dof)
    if joint_limits is not None and len(joint_limits) != 2:
        raise ValidationError("joint_limits 必须包含下限和上限，未指定的一侧可为 None")

    target_xy = np.asarray(target_pose.position, dtype=float)[:2]
    dof = model.dof
    lower, upper = (None, None) if joint_limits is None else joint_limits
    for bound_name, bound in (("joint_limits.lower", lower), ("joint_limits.upper", upper)):
        if bound is not None:
            as_vector(bound, bound_name, length=dof)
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
        lam = max(damping, MIN_DAMPING)
        converged = error <= inner_tol
        for _ in range(max_iterations):
            if deadline is not None and time.perf_counter() > deadline:
                return q, False, error, "timeout"
            if converged:
                break
            e = target_xy - fk_xy(q)
            jacobian = compute_jacobian(q, model)[:2, :]  # 2×dof
            improved = False
            for _ in range(MAX_DAMPING_ATTEMPTS):
                try:
                    # DLS：solve(JᵀJ + λI, Jᵀe)
                    dq = np.linalg.solve(jacobian.T @ jacobian + lam * np.eye(dof), jacobian.T @ e)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                for _ in range(MAX_BACKTRACK_ATTEMPTS):
                    trial_q = clip(q + dq)
                    trial_error = float(np.linalg.norm(target_xy - fk_xy(trial_q)))
                    if trial_error < error:
                        q, error, improved = trial_q, trial_error, True
                        lam = max(lam * 0.3, MIN_DAMPING)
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
        starts.insert(0, seed_q)
    for start in starts:
        if np.shape(start) != (dof,) or not np.all(np.isfinite(start)):
            raise ValidationError("IK 初始关节向量必须与 dof 匹配且为有限值")

    rng = np.random.default_rng(RANDOM_SEED)
    low, high = np.clip(-np.pi, lo, hi), np.clip(np.pi, lo, hi)
    for _ in range(RANDOM_STARTS):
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


def check_joint_limits(
    q: np.ndarray,
    model: RobotModel,
    tolerance: float = LIMIT_TOLERANCE,
) -> tuple[bool, np.ndarray]:
    """关节限位检查，返回 (是否在限位内, 裁剪后的关节角)。

    数学::

        clipped = clip(q, q_lower, q_upper)
        within  = all( |clipped − q| <= tolerance )

    ``tolerance`` 必须非负且有限，默认 1e-9（与 ``RobotModel.within_limits``
    的容差一致）。输入 q 必须为 (dof,) 有限向量；形状不匹配会抛
    ValidationError，不会通过 numpy 广播产生虚假的 True。
    """
    _validate_model_for_limits(model)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValidationError("tolerance 必须为非负有限值", tolerance=tolerance)
    q = as_vector(q, "joint_positions", length=model.dof)
    clipped = model.clip_to_limits(q)
    within = bool(np.all(np.abs(clipped - q) <= tolerance))
    return within, clipped


def check_reachability(
    target_pose: Pose,
    model: RobotModel,
    tolerance: float = DEFAULT_POSITION_TOLERANCE,
) -> IKResult:
    """可达性分析：尝试 position-only IK 并返回明确状态。

    数学上等价于 ``inverse_kinematics(target_pose, model,
    seed_q=home_configuration, position_tolerance=tolerance)``；``status == "ok"``
    视为可达。不可达时返回的 ``joint_positions`` 是最接近目标的尝试解，
    不能当作有效 IK 解使用。
    """
    return inverse_kinematics(
        target_pose, model, seed_q=model.home_configuration, position_tolerance=tolerance,
    )
