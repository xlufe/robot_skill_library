"""common.kinematics.skills — 运动学技能（L1）。

5 个技能共享同一模型契约：``RobotModel(kinematics_type="planar_revolute")``
（dof 个转动关节绕基座 z 轴，连杆沿局部 x 方向延伸）。

统一约定（与 core/types.py COORDINATE_CONVENTIONS、ROS 2 tf2 一致）：
- 关节角单位 rad；长度单位 m；角度 rad；
- 四元数顺序 (x, y, z, w)；
- 世界/基座系右手系、Z 向上；
- 模型输入 ``robot_model`` 可选：显式传入时优先使用，否则取执行上下文的模型。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, SkillParameter,
    ValidationError, VerificationInfo,
)
from .core import (
    DEFAULT_MAX_ITERATIONS, DEFAULT_POSITION_TOLERANCE, LIMIT_TOLERANCE,
    forward_kinematics, compute_jacobian, inverse_kinematics,
    check_joint_limits, check_reachability, MODEL_BASE_FRAME,
)


def _robot_model_spec() -> SkillParameter:
    """所有运动学技能共享的可选模型输入。"""
    return SkillParameter(
        "robot_model", "RobotModel", required=False, allows_none=True,
        description="可选显式模型；缺省时使用执行上下文中的模型（纯计算输入）",
        semantic="planar_revolute 串联转动关节模型，dof 与 joint_positions 维度一致",
    )


def _resolve_model(inputs, context):
    """按优先级取模型：显式输入 > 上下文模型；两者都没有时明确报错。"""
    model = inputs.get("robot_model")
    if model is not None:
        return model
    if context is None:
        raise ValidationError("缺少 robot_model，且没有可用的执行上下文")
    return context.require_model()


class ForwardKinematicsSkill(BaseSkill):
    """正运动学：关节角 → 末端位姿。

    数学见 ``common.kinematics.core.forward_kinematics``：
    ``p_end = Σ l_j·[cos θ_j, sin θ_j, 0]``，``R_end = Rz(Σ q_j)``。
    """

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.forward_kinematics", name="Forward Kinematics",
            description="平面转动关节串联臂正运动学：关节角 → 末端位姿（base 系）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(_robot_model_spec(),),
            outputs={"end_effector_pose": "Pose"},
            units={
                "joint_positions": "rad",
                "end_effector_pose.position": "m",
                "end_effector_pose.orientation": "dimensionless",
            },
            output_semantics={
                "end_effector_pose": (
                    "末端位姿：position 单位 m，orientation 为绕基座 z 轴累计角的单位四元数 "
                    "(x,y,z,w)，frame_id='base'"
                ),
            },
            frame_requirement=(
                "输入为关节角（rad）；输出位姿固定 frame_id='base'，即模型基座系。"
                "模型 kinematics_type 必须为 planar_revolute。"
            ),
            scope=(
                "仅支持 planar_revolute 平面串联转动关节臂；末端姿态只含绕 z 的累计角，"
                "不提供 3D 姿态自由度。dof 由 RobotModel 决定（>=1）。"
            ),
            unsupported_conditions=(
                "非 planar_revolute 模型", "joint_positions 维度与 dof 不一致", "含 NaN/Inf",
            ),
            success_criteria=(
                "输出 Pose 位置有限且 frame_id='base'",
                "零位形时末端位置等于各连杆长度之和",
            ),
            tags=["kinematics", "fk"],
            math_formula="p_end=Σ_j l_j·[cos θ_j, sin θ_j, 0]，θ_j=Σ_{k≤j} q_k；"
                          "R_end=Rz(θ_end)，q_end=(0,0,sin(θ_end/2),cos(θ_end/2))",
            algorithm="校验关节角 (dof,) 后复用 common.kinematics.core.forward_kinematics："
                      "逐关节累加绝对角与位置，末端姿态取累计角的 z 轴旋转",
            exceptions=(
                "VALIDATION_ERROR: joint_positions 非 (dof,)、含 NaN/Inf",
                "VALIDATION_ERROR: 模型非 planar_revolute 或缺失",
            ),
            examples=(
                {"inputs": {"joint_positions": [0.0, 0.0, 0.0]},
                 "outputs": {"end_effector_pose": {"$type": "Pose",
                                                   "position": [0.7, 0.0, 0.0],
                                                   "orientation": [0, 0, 0, 1],
                                                   "frame_id": "base"}}},
            ),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        return {"end_effector_pose": forward_kinematics(inputs["joint_positions"], model)}

    def verify(self, result, context=None):
        pose = result.get("end_effector_pose")
        ok = (
            pose is not None
            and pose.frame_id == MODEL_BASE_FRAME
            and np.all(np.isfinite(pose.position))
            and abs(float(np.linalg.norm(pose.orientation)) - 1.0) <= 1e-9
        )
        return VerificationInfo(ok, {"pose_in_base_frame": ok})


class InverseKinematicsSkill(BaseSkill):
    """逆运动学（position-only，DLS + 自适应阻尼 + 多起点）。

    数学见 ``common.kinematics.core.inverse_kinematics``：

        Δq = (JᵀJ + λI)⁻¹ Jᵀ e，e = p_target_xy − FK(q)_xy
    """

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.inverse_kinematics", name="Inverse Kinematics",
            description="平面机械臂 position-only 逆运动学：目标位姿 → 关节角（数值解）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"target_pose": "Pose"},
            parameter_specs=(
                _robot_model_spec(),
                SkillParameter(
                    "position_tolerance", "float", required=False,
                    default=DEFAULT_POSITION_TOLERANCE, description="位置收敛容差",
                    unit="m", value_range=(1e-9, 1.0),
                    semantic="FK 回代 XY 误差 <= 该值时视为收敛",
                ),
                SkillParameter(
                    "max_iterations", "int", required=False,
                    default=DEFAULT_MAX_ITERATIONS, description="单起点最大迭代次数",
                    value_range=(0.0, 10000.0),
                    semantic="0 表示只评估起点、不迭代",
                ),
                SkillParameter(
                    "timeout_s", "float", required=False, default=None, allows_none=True,
                    description="可选墙钟超时（秒）；None 表示不限制",
                    unit="s", value_range=(0.0, 3600.0),
                ),
            ),
            outputs={
                "joint_positions": "np.ndarray", "converged": "bool", "error_m": "float",
                "status": "str", "reason": "str", "tolerance_m": "float",
            },
            units={"error_m": "m", "tolerance_m": "m", "joint_positions": "rad"},
            frame_requirement=(
                "target_pose 的 frame_id 必须为 'base' 或 'world'（本库约定两者重合）；"
                "position 的 z 必须为 0（position-only），orientation 必须为恒等四元数。"
                "不匹配会抛 ConfigurationError，不做静默投影。"
            ),
            output_semantics={
                "joint_positions": (
                    "形状 (dof,) 的关节角（rad）。status='ok' 时为满足容差的有效解；"
                    "status='unreachable'/'timeout' 时为最接近目标的尝试解，不可当作有效 IK 解"
                ),
                "converged": "布尔值，等价于 status == 'ok'",
                "error_m": "FK 回代后的 XY 位置误差（m），即 ‖p_target_xy − FK(q)_xy‖₂",
                "status": "枚举：ok（收敛）| unreachable（超出工作空间）| timeout（超时）",
                "reason": "status != 'ok' 时的中文原因；ok 时为空字符串",
                "tolerance_m": "本次求解实际采用的 position_tolerance（m）",
            },
            scope=(
                "仅支持平面 XY 位置求解（z=0、末端姿态恒等）；不求解 Z 高度与末端姿态。"
                "任意 dof >= 1；固定随机种子，同一输入结果可复现。"
            ),
            unsupported_conditions=(
                "非零 Z 目标", "非恒等末端姿态", "frame_id 不是 base/world",
            ),
            success_criteria=(
                "position-only IK 收敛（status='ok'）且 error_m <= position_tolerance",
                "返回 joint_positions 形状为 (dof,) 且满足模型关节限位",
            ),
            tags=["kinematics", "ik"],
            math_formula="e=p_target_xy−FK(q)_xy；Δq=(JᵀJ+λI)⁻¹Jᵀe；q←clip(q+αΔq, q_lo, q_hi)，"
                          "多起点 + 自适应阻尼的 DLS 迭代",
            algorithm="复用 common.kinematics.core.inverse_kinematics（DLS + 自适应阻尼 + 多起点）；"
                      "返回 status=ok/unreachable/timeout 与最接近解，不把不可达伪装成收敛",
            exceptions=(
                "VALIDATION_ERROR: target_pose frame 非 base/world、z 非 0 或姿态非恒等",
                "VALIDATION_ERROR: joint_positions/模型非法",
            ),
            examples=(
                {"inputs": {"target_pose": {"$type": "Pose", "position": [0.5, 0.2, 0.0],
                                            "orientation": [0, 0, 0, 1], "frame_id": "base"}},
                 "outputs": {"status": "ok", "converged": True, "error_m": 0.0}},
            ),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        tolerance = float(inputs.get("position_tolerance", DEFAULT_POSITION_TOLERANCE))
        max_iterations = int(inputs.get("max_iterations", DEFAULT_MAX_ITERATIONS))
        timeout_s = inputs.get("timeout_s")
        result = inverse_kinematics(
            inputs["target_pose"], model,
            position_tolerance=tolerance,
            max_iterations=max_iterations,
            timeout_s=None if timeout_s is None else float(timeout_s),
        )
        return {
            "joint_positions": result.joint_positions,
            "converged": result.converged,
            "error_m": result.error_m,
            "status": result.status,
            "reason": result.reason,
            "tolerance_m": tolerance,
        }

    def verify(self, result, context=None):
        status_ok = result.get("status") == "ok"
        error_within = bool(result.get("error_m", float("inf")) <= result.get("tolerance_m", 0.0))
        ok = status_ok and bool(result.get("converged")) and error_within
        return VerificationInfo(ok, {
            "ik_converged": ok, "status_ok": status_ok, "error_within_tolerance": error_within,
        })


class ComputeJacobianSkill(BaseSkill):
    """末端位置雅可比。

    数学：``J_i = ẑ × (p_end − p_i)``，``J ∈ R^{3×dof}``，``J[2,:] ≡ 0``。
    """

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.compute_jacobian", name="Compute Jacobian",
            description="平面机械臂末端位置雅可比矩阵 (3 × dof)",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(_robot_model_spec(),),
            outputs={"jacobian": "np.ndarray"},
            units={
                "joint_positions": "rad",
                "jacobian": "m/rad（第 0、1 行）；第 2 行恒为 0",
            },
            output_semantics={
                "jacobian": (
                    "形状 (3, dof) 的位置雅可比：第 0/1 行为末端 XY 对关节角的偏导（m/rad），"
                    "第 2 行恒为 0。不是包含角速度行的 6D 几何雅可比。"
                ),
            },
            frame_requirement=(
                "雅可比在基座系（frame_id='base'）中表达；输入关节角单位 rad。"
            ),
            scope=(
                "仅 planar_revolute 平面臂的位置雅可比（3 × dof，末行恒 0）；"
                "不返回姿态雅可比/角速度映射。"
            ),
            unsupported_conditions=(
                "非 planar_revolute 模型", "joint_positions 维度与 dof 不一致", "含 NaN/Inf",
            ),
            success_criteria=(
                "输出形状为 (3, dof)", "第 2 行全为 0", "与 FK 有限差分数值导数一致",
            ),
            tags=["kinematics", "jacobian"],
            math_formula="J_i = ẑ × (p_end − p_i) = [−(p_end−p_i)_y, (p_end−p_i)_x, 0]ᵀ；"
                          "J ∈ R^{3×dof}，J[2,:]≡0",
            algorithm="复用 common.kinematics.core.compute_jacobian：逐关节取旋转轴 ẑ 与末端相对位置叉乘",
            exceptions=(
                "VALIDATION_ERROR: joint_positions 维度与 dof 不一致或含 NaN/Inf",
                "VALIDATION_ERROR: 模型非 planar_revolute",
            ),
            examples=(
                {"inputs": {"joint_positions": [0.0, 0.0, 0.0]},
                 "outputs": {"jacobian": [[0.0, 0.25, 0.15], [0.7, 0.4, 0.15],
                                          [0.0, 0.0, 0.0]]}},
            ),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        return {"jacobian": compute_jacobian(inputs["joint_positions"], model)}

    def verify(self, result, context=None):
        jacobian = np.asarray(result.get("jacobian"), dtype=float)
        ok = (
            jacobian.ndim == 2
            and jacobian.shape[0] == 3
            and jacobian.shape[1] >= 1
            and np.all(np.isfinite(jacobian))
            and bool(np.all(jacobian[2, :] == 0.0))
        )
        return VerificationInfo(ok, {"jacobian_shape_and_row3": ok})


class CheckJointLimitsSkill(BaseSkill):
    """关节限位检查（布尔判定型技能）。

    数学：``clipped = clip(q, lower, upper)``，``within = all(|clipped − q| <= tolerance)``。
    """

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.check_joint_limits", name="Check Joint Limits",
            description="检查关节限位并给出裁剪值（布尔判定，超限不视为执行失败）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(
                _robot_model_spec(),
                SkillParameter(
                    "tolerance", "float", required=False, default=LIMIT_TOLERANCE,
                    description="限位容差，按各关节原始单位（revolute rad / prismatic m）比较",
                    unit=None, value_range=(0.0, 1.0),
                ),
            ),
            outputs={"within_limits": "bool", "clipped": "np.ndarray"},
            units={"joint_positions": "rad（revolute）或 m（prismatic）",
                   "clipped": "rad（revolute）或 m（prismatic）",
                   "tolerance": "各关节原始单位（rad 或 m）"},
            output_semantics={
                "within_limits": (
                    "布尔判定：所有关节均满足 lower-tolerance <= q <= upper+tolerance 时为 True；"
                    "False 是合法的否定评估，不表示技能执行失败"
                ),
                "clipped": "形状 (dof,) 的关节值，被裁剪到模型硬限位 [lower, upper]；"
                           "revolute 为 rad，prismatic 为 m",
            },
            frame_requirement=(
                "关节值在模型关节空间中表达；revolute 为 rad，prismatic 为 m，"
                "不涉及笛卡尔坐标系。"),
            scope=(
                "仅对传入模型的已建模关节逐关节做静态硬限位检查与裁剪（支持 planar_revolute 与 serial_chain）。"
                "不检查未建模关节、整机动力学、速度/加速度/碰撞，也不能清除或复位运行时 safety_stop。"
            ),
            unsupported_conditions=(
                "joint_positions 维度与 dof 不一致", "含 NaN/Inf",
                "未建模关节或整机动态安全评估", "清除/复位 RLL Runtime 安全保护",
            ),
            success_criteria=(
                "返回 (dof,) 的 clipped 且全部有限",
                "within_limits 与 |clipped−q| <= tolerance 的判定一致",
            ),
            tags=["kinematics", "joint_limits", "limits", "static_check"],
            math_formula="clipped = clip(q, q_lower, q_upper)；within = all(|clipped−q| <= tolerance)",
            algorithm="复用 common.kinematics.core.check_joint_limits：比较原始与裁剪后的关节角",
            exceptions=(
                "VALIDATION_ERROR: joint_positions 维度与 dof 不一致或含 NaN/Inf",
                "VALIDATION_ERROR: tolerance 为负/非有限",
            ),
            examples=(
                {"inputs": {"joint_positions": [0.0, 0.0, 0.0]},
                 "outputs": {"within_limits": True, "clipped": [0.0, 0.0, 0.0]}},
            ),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        tolerance = float(inputs.get("tolerance", LIMIT_TOLERANCE))
        within, clipped = check_joint_limits(inputs["joint_positions"], model, tolerance=tolerance)
        return {"within_limits": within, "clipped": clipped}

    def verify(self, result, context=None):
        clipped = np.asarray(result.get("clipped"), dtype=float)
        reported = isinstance(result.get("within_limits"), (bool, np.bool_))
        ok = reported and clipped.ndim == 1 and clipped.size >= 1 and bool(np.all(np.isfinite(clipped)))
        return VerificationInfo(ok, {"limits_result_reported": ok})


class CheckReachabilitySkill(BaseSkill):
    """可达性分析（布尔判定型技能，内部调用 position-only IK）。

    数学：可达 ⇔ position-only IK 收敛，即 ``‖p_target_xy − FK(q)_xy‖₂ <= tolerance``。
    """

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.check_reachability", name="Check Reachability",
            description="平面机械臂 position-only 可达性分析（布尔判定，不可达不视为执行失败）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"target_pose": "Pose"},
            parameter_specs=(
                _robot_model_spec(),
                SkillParameter(
                    "tolerance", "float", required=False,
                    default=DEFAULT_POSITION_TOLERANCE,
                    description="可达判定的位置容差", unit="m", value_range=(1e-9, 1.0),
                ),
            ),
            outputs={
                "reachable": "bool", "joint_positions": "np.ndarray",
                "error_m": "float", "status": "str", "reason": "str",
            },
            units={"error_m": "m", "joint_positions": "rad", "tolerance": "m"},
            frame_requirement=(
                "target_pose 的 frame_id 必须为 'base' 或 'world'（本库约定两者重合）；"
                "position 的 z 必须为 0，orientation 必须为恒等四元数。"
            ),
            output_semantics={
                "reachable": (
                    "布尔判定：position-only IK 在 tolerance 内收敛时为 True；"
                    "False 是合法否定评估，不表示技能执行失败"
                ),
                "joint_positions": (
                    "形状 (dof,) 的关节角（rad）：reachable=True 时为有效 IK 解；"
                    "False 时为最接近目标的尝试解，不可当作有效解使用"
                ),
                "error_m": "FK 回代 XY 误差（m），即 ‖p_target_xy − FK(q)_xy‖₂",
                "status": "枚举：ok（可达）| unreachable（不可达）| timeout（超时）",
                "reason": "status != 'ok' 时的中文原因",
            },
            scope=(
                "仅判断平面 XY 位置可达性（z=0、末端姿态恒等）；"
                "不判断姿态可达性、碰撞、动力学约束。"
            ),
            unsupported_conditions=(
                "非零 Z 目标", "非恒等末端姿态", "frame_id 不是 base/world",
            ),
            success_criteria=(
                "返回 reachable/status/error_m 三个判定字段",
                "reachable=True 时 FK 回代误差 <= tolerance",
            ),
            tags=["kinematics", "planning"],
            math_formula="reachable ⇔ inverse_kinematics(target, seed=home) 的 status=='ok' 且 "
                          "error_m <= tolerance（平面位置可达性）",
            algorithm="复用 common.kinematics.core.check_reachability：以 home 位形为初值做一次 "
                      "position-only IK，返回 reachable/status/error_m",
            exceptions=(
                "VALIDATION_ERROR: target_pose frame 非 base/world、z 非 0 或姿态非恒等",
                "VALIDATION_ERROR: 模型非法",
            ),
            examples=(
                {"inputs": {"target_pose": {"$type": "Pose", "position": [0.4, 0.1, 0.0],
                                            "orientation": [0, 0, 0, 1], "frame_id": "base"}},
                 "outputs": {"reachable": True, "status": "ok"}},
            ),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        tolerance = float(inputs.get("tolerance", DEFAULT_POSITION_TOLERANCE))
        result = check_reachability(inputs["target_pose"], model, tolerance=tolerance)
        return {
            "reachable": result.success,
            "joint_positions": result.joint_positions,
            "error_m": result.error_m,
            "status": result.status,
            "reason": result.reason,
        }

    def verify(self, result, context=None):
        ok = (
            isinstance(result.get("reachable"), (bool, np.bool_))
            and isinstance(result.get("status"), str)
            and np.isfinite(result.get("error_m", float("nan")))
        )
        return VerificationInfo(ok, {"reachability_result_reported": ok})
