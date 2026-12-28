"""common.kinematics.skills_3d — V9.2 四个三维运动学技能。

固定 skill_id：
- ``common.kinematics.forward_kinematics_3d``
- ``common.kinematics.inverse_kinematics_3d``
- ``common.kinematics.compute_jacobian_6d``
- ``common.kinematics.check_reachability_3d``

本模块只做技能边界校验、Metadata 与结果包装；数学在 ``core_3d``。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, Pose, RobotModel, SkillCategory, SkillLevel, SkillMetadata, SkillParameter,
    ValidationError, VerificationInfo,
)
from .core_3d import (
    DEFAULT_DAMPING, DEFAULT_MAX_ITERATIONS, DEFAULT_ORIENTATION_TOLERANCE,
    DEFAULT_POSITION_TOLERANCE, DEFAULT_RANDOM_STARTS, IK_3D_EXTENSION_KEYS,
    STATUS_CONVERGED, check_reachability_3d, compute_jacobian_6d,
    forward_kinematics_3d, inverse_kinematics_3d, inverse_kinematics_3d_with_report,
)


def _model_spec() -> SkillParameter:
    return SkillParameter(
        "robot_model", "RobotModel", required=False, allows_none=True,
        description="可选显式 serial_chain 模型；缺省时使用执行上下文模型",
        semantic=(
            "kinematics_type=serial_chain；joints 按 base→ee 顺序排列且长度等于 dof；"
            "joints[].origin_quaternion 为 [x, y, z, w] 单位四元数（父连杆系→关节零位系），"
            "origin_position 单位 m；base_frame 缺省为 'base'"
        ),
    )


def _resolve_model(inputs, context):
    model = inputs.get("robot_model")
    if model is not None:
        return model
    if context is None:
        raise ValidationError("缺少 robot_model，且没有可用的执行上下文")
    return context.require_model()


def _finite_array(value) -> bool:
    array = np.asarray(value, dtype=float)
    return bool(array.size and np.all(np.isfinite(array)))


def _pose_matches(pose: Pose, model: RobotModel) -> bool:
    return (isinstance(pose, Pose) and pose.frame_id == model.base_frame
            and _finite_array(pose.position) and _finite_array(pose.orientation)
            and abs(float(np.linalg.norm(pose.orientation)) - 1.0) <= 1e-9)


FK_OUTPUTS = {
    "end_effector_pose": "Pose",
    "joint_origins_base": "np.ndarray",
    "joint_axes_base": "np.ndarray",
}

IK_OUTPUTS = {
    "joint_positions": "np.ndarray", "converged": "bool", "status": "str",
    "position_error_m": "float", "orientation_error_rad": "float", "iterations": "int",
    "candidate_count": "int", "alternatives": "list",
    "best_attempt_joint_positions": "np.ndarray",
    "best_attempt_position_error_m": "float", "best_attempt_orientation_error_rad": "float",
    "position_reachable": "bool", "pose_reachable": "bool", "reachability_evidence": "str",
    "seed_status_counts": "dict", "final_damping": "float", "budget_exhausted": "bool",
    "diagnostic_configuration": "str", "diagnostic_scale_available": "bool",
    "condition_number": "float", "singular_at_solution": "bool", "stall_reason": "str",
    "redundancy_optimized": "bool", "primary_task_full_row_rank": "bool",
    "primary_task_exact": "bool", "least_squares_projection_preserved": "bool",
    "null_space_dimension": "int", "rank_z": "int", "sigma_min_z": "float",
    "sigma_ratio_z": "float", "near_singular": "bool",
}

IK_OUTPUT_SEMANTICS = {
    "joint_positions": "仅 CONVERGED 非空；经 FK 验证的最佳有效解（rad 或 m）",
    "converged": "等价于 status == CONVERGED",
    "status": "CONVERGED / GEOMETRICALLY_UNREACHABLE / TIMEOUT / MAX_ITERATIONS / SINGULAR_STALL",
    "position_error_m": "最佳有效解的 base 系位置误差范数（m）；无有效解为 null",
    "orientation_error_rad": "最佳有效解的主值旋转角（rad）；position 模式仅供观察",
    "iterations": "选定位形所在 seed 的迭代号；初值或未评估为 0",
    "candidate_count": "去重后的全部有效解数量（含最佳解），不受 include_alternatives 影响",
    "alternatives": "include_alternatives=false 时必为 []; true 时排除最佳解并提供至多 max_solutions 个额外解",
    "best_attempt_joint_positions": "所有已评估点中代价最低的尝试，不授权执行",
    "best_attempt_position_error_m": "最佳尝试的位置误差（m）；无评估为 null",
    "best_attempt_orientation_error_rad": "最佳尝试的姿态误差（rad）；无评估为 null",
    "position_reachable": "position 或 full_pose 任一有效解为 true；几何证明为 false；其余 null",
    "pose_reachable": "仅 full_pose 有效解为 true；几何证明为 false；position 模式恒为 null",
    "reachability_evidence": "ik_solution / position_workspace_upper_bound / none",
    "seed_status_counts": "实际启动 seed 的终态计数；几何提前退出为 {}",
    "final_damping": "选定位形使用的阻尼；无评估为 null",
    "budget_exhausted": "全局截止是否截断搜索或阻止后续启动",
    "diagnostic_configuration": "诊断位形来源：solution / best_attempt / null",
    "diagnostic_scale_available": "诊断位形是否有可用特征长度",
    "condition_number": "诊断位形 J_s 的条件数；仅满数值秩且尺度可用时有值",
    "singular_at_solution": "诊断位形的几何奇异判断；缺依据为 null",
    "stall_reason": "仅 SINGULAR_STALL 时的 joint_limit / near_singular / no_progress",
    "redundancy_optimized": "v1 恒为 false（不执行二级冗余优化）",
    "primary_task_full_row_rank": "诊断位形 rank_z == m 时为 true",
    "primary_task_exact": "诊断位形当前 b 的有效列空间残差在容差内",
    "least_squares_projection_preserved": "v1 不施加零空间步，位形诊断时为 true",
    "null_space_dimension": "N − rank_z",
    "rank_z": "选定位形加权求解矩阵的有效数值秩",
    "sigma_min_z": "保留的最小奇异值；无保留值或位形为 null",
    "sigma_ratio_z": "保留的最小/最大奇异值之比",
    "near_singular": "rank_z==0 或 sigma_ratio_z < 1e-6",
}

JAC_OUTPUTS = {
    "jacobian": "np.ndarray", "linear_jacobian": "np.ndarray",
    "angular_jacobian": "np.ndarray", "normalized_jacobian": "np.ndarray",
    "characteristic_length_m": "float", "diagnostic_scale_available": "bool",
    "joint_scales": "np.ndarray", "rank": "int", "task_dimension": "int",
    "is_singular": "bool", "is_task_underactuated": "bool",
    "singular_values": "np.ndarray", "rank_tolerance": "float",
    "singular_threshold": "float", "condition_number": "float",
}

JAC_OUTPUT_SEMANTICS = {
    "jacobian": "6×N 几何 Jacobian，行顺序 [Jv; Jw]，base 系、末端点表达",
    "linear_jacobian": "3×N 线速度块 Jv",
    "angular_jacobian": "3×N 角速度块 Jw；prismatic 列为零",
    "normalized_jacobian": "J_s = T_x J_geom S；缺特征长度为 null",
    "characteristic_length_m": "实际采用的 ℓ（m）；缺尺度为 null",
    "diagnostic_scale_available": "是否有可用 ℓ",
    "joint_scales": "实际采用的 N 维关节列尺度",
    "rank": "J_s 的数值秩；缺尺度为 null",
    "task_dimension": "固定为 6",
    "is_singular": "rank_s < min(6,N)；缺尺度为 null",
    "is_task_underactuated": "N < 6，与 ℓ 无关",
    "singular_values": "J_s 降序奇异值，长度 min(6,N)；缺尺度为 null",
    "rank_tolerance": "J_s 的秩容差；缺尺度为 null",
    "singular_threshold": "与 rank_tolerance 同值",
    "condition_number": "仅 ℓ 有效且 rank_s=min(6,N) 时为有限值",
}

REACH_OUTPUTS = {
    "position_ik_status": "str", "pose_ik_status": "str",
    "position_ik_attempted": "bool", "pose_ik_attempted": "bool",
    "position_reachable": "bool", "pose_reachable": "bool",
    "position_reachability_evidence": "str", "pose_reachability_evidence": "str",
    "position_ik_joint_positions": "np.ndarray", "position_ik_position_error_m": "float",
    "position_ik_best_attempt_joint_positions": "np.ndarray",
    "position_ik_best_attempt_position_error_m": "float",
    "pose_ik_joint_positions": "np.ndarray", "pose_ik_position_error_m": "float",
    "pose_ik_orientation_error_rad": "float",
    "pose_ik_best_attempt_joint_positions": "np.ndarray",
    "pose_ik_best_attempt_position_error_m": "float",
    "pose_ik_best_attempt_orientation_error_rad": "float",
    "geometric_bound_ok": "bool", "geometric_bound_m": "float",
    "geometric_distance_m": "float", "position_ik_seed_status_counts": "dict",
    "pose_ik_seed_status_counts": "dict", "elapsed_s": "float", "budget_exhausted": "bool",
}

REACH_OUTPUT_SEMANTICS = {
    "position_ik_status": "position 分支自身状态；共享几何提前排除时为 GEOMETRICALLY_UNREACHABLE；未启动为 null",
    "pose_ik_status": "full_pose 分支自身状态；未启动为 null",
    "position_ik_attempted": "是否实际进入 position 求解",
    "pose_ik_attempted": "是否实际进入 full_pose 求解",
    "position_reachable": "position 或 full_pose 任一有效解为 true；共享几何证明为 false；其余 null",
    "pose_reachable": "仅 full_pose 有效解为 true；共享几何证明为 false；其余 null",
    "position_reachability_evidence": "position_ik_solution / full_pose_ik_solution / position_workspace_upper_bound / none",
    "pose_reachability_evidence": "pose_ik_solution / position_workspace_upper_bound / none",
    "position_ik_joint_positions": "position 有效解；无有效解为 null",
    "position_ik_position_error_m": "position 有效解的位置误差；无有效解为 null",
    "position_ik_best_attempt_joint_positions": "position 最佳尝试；未评估为 null",
    "position_ik_best_attempt_position_error_m": "position 最佳尝试误差；未评估为 null",
    "pose_ik_joint_positions": "full_pose 有效解；无有效解为 null",
    "pose_ik_position_error_m": "full_pose 有效解位置误差；无有效解为 null",
    "pose_ik_orientation_error_rad": "full_pose 有效解姿态误差；无有效解为 null",
    "pose_ik_best_attempt_joint_positions": "full_pose 最佳尝试；未评估为 null",
    "pose_ik_best_attempt_position_error_m": "full_pose 最佳尝试位置误差；未评估为 null",
    "pose_ik_best_attempt_orientation_error_rad": "full_pose 最佳尝试姿态误差；未评估为 null",
    "geometric_bound_ok": "目标距离是否通过容差扩展上界筛查",
    "geometric_bound_m": "模型导出的位置上界 B（m）",
    "geometric_distance_m": "目标距 base 原点的距离 d（m）",
    "position_ik_seed_status_counts": "position 实际启动 seed 的终态计数",
    "pose_ik_seed_status_counts": "full_pose 实际启动 seed 的终态计数",
    "elapsed_s": "共享检查后两次求解及诊断收尾的总耗时（s）；几何提前返回为 0",
    "budget_exhausted": "全局截止是否截断搜索或阻止后续求解启动",
}


class ForwardKinematics3DSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.forward_kinematics_3d",
            name="Forward Kinematics 3D",
            description="三维串联链正运动学：关节值 → 末端位姿、关节原点与轴（base 系）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(_model_spec(),),
            outputs=FK_OUTPUTS,
            output_semantics={
                "end_effector_pose": "末端位姿，frame_id=robot_model.base_frame；位置 m、姿态单位四元数 xyzw",
                "joint_origins_base": "(N,3) 关节原点，base 系，m；行顺序与 joints 一致",
                "joint_axes_base": "(N,3) 关节轴单位向量，base 系，无量纲；行顺序与 joints 一致",
            },
            units={"joint_positions": "rad（revolute）或 m（prismatic）",
                   "end_effector_pose.position": "m",
                   "joint_origins_base": "m", "joint_axes_base": "dimensionless"},
            frame_requirement=(
                "输入关节值在各自关节单位中表达；输出与 target_pose 均使用 "
                "robot_model.base_frame。"),
            preconditions=("robot_model.kinematics_type == 'serial_chain'", "joints 非空且长度等于 dof"),
            unsupported_conditions=("planar_revolute 模型", "分支/闭链/浮动基座", "NaN/Inf 或错维输入"),
            success_criteria=("Pose.frame_id == base_frame", "原点/轴形状为 (N,3) 且有限"),
            scope="N 自由度 revolute/prismatic 串联链；不检查限位、碰撞或动力学。",
            tags=["kinematics", "fk", "3d"],
            math_formula=("A_i=F_{i-1}·Trans(origin_position_i)·Rot(origin_quaternion_i)；"
                          "F_i=A_i·M_i(q_i)；T_ee=F_N·T_offset"),
            algorithm="按 joints 顺序累乘固定 origin 与关节运动，输出末端 Pose 与逐关节 p_i、z_i。",
            exceptions=("VALIDATION_ERROR: 模型/关节值非法", "VALIDATION_ERROR: frame/形状错误"),
            examples=({"inputs": {"joint_positions": [0.0, 0.0, 0.0]},
                       "outputs": {"end_effector_pose": {"$type": "Pose",
                                                         "position": [1.0, 0.0, 0.0],
                                                         "orientation": [0, 0, 0, 1],
                                                         "frame_id": "base"},
                                   "joint_origins_base": [[0, 0, 0], [0.5, 0, 0], [1, 0, 0]],
                                   "joint_axes_base": [[0, 0, 1], [0, 0, 1], [0, 0, 1]]}},),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        result = forward_kinematics_3d(inputs["joint_positions"], model)
        return {
            "end_effector_pose": result.end_effector_pose,
            "joint_origins_base": result.joint_origins_base,
            "joint_axes_base": result.joint_axes_base,
        }

    def verify(self, result, context=None):
        pose = result.get("end_effector_pose")
        origins = np.asarray(result.get("joint_origins_base"), dtype=float)
        axes = np.asarray(result.get("joint_axes_base"), dtype=float)
        ok = (isinstance(pose, Pose) and _finite_array(pose.position)
              and _finite_array(pose.orientation) and origins.ndim == 2 and origins.shape[1] == 3
              and axes.shape == origins.shape and np.all(np.isfinite(origins))
              and np.all(np.isfinite(axes)))
        return VerificationInfo(bool(ok), {"fk_3d_outputs": bool(ok)})


class InverseKinematics3DSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.inverse_kinematics_3d",
            name="Inverse Kinematics 3D",
            description="三维串联链 position/full-pose 加权 DLS IK（限位、多起点、多解、诊断）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"target_pose": "Pose"},
            parameter_specs=(
                _model_spec(),
                SkillParameter("mode", "str", required=False, default="position",
                               description="position 或 full_pose",
                               semantic="默认 position 仅校验位置误差（orientation_error_rad 仅供观察）；需同时收敛姿态时请显式传 full_pose"),
                SkillParameter("position_tolerance", "float", required=False,
                               default=DEFAULT_POSITION_TOLERANCE, unit="m", value_range=(1e-12, 1.0),
                               description="FK 位置误差上限", semantic="position/full_pose 共用"),
                SkillParameter("orientation_tolerance", "float", required=False,
                               default=DEFAULT_ORIENTATION_TOLERANCE, unit="rad", value_range=(1e-12, 1.0),
                               description="full_pose 旋转角误差上限", semantic="仅 full_pose 使用"),
                SkillParameter("max_iterations", "int", required=False,
                               default=DEFAULT_MAX_ITERATIONS, value_range=(1, 100000),
                               description="每个 seed 的外层迭代上限", semantic=">=1"),
                SkillParameter("damping", "float", required=False, default=DEFAULT_DAMPING,
                               value_range=(1e-12, 1e6), description="初始 DLS 阻尼",
                               semantic="每个 seed 独立裁剪到 [1e-6,1e3]"),
                SkillParameter("random_starts", "int", required=False,
                               default=DEFAULT_RANDOM_STARTS, value_range=(0, 1000),
                               description="固定 RNG 的附加起点数", semantic=">=0"),
                SkillParameter("timeout_s", "float", required=False, default=None, allows_none=True,
                               unit="s", value_range=(1e-12, 1e6),
                               description="全局截止（秒）；None 表示无截止"),
                SkillParameter("task_weights", "np.ndarray", required=False, default=None,
                               allows_none=True, description="(m,) 正对角或 (m,m) SPD 任务权重"),
                SkillParameter("joint_weights", "np.ndarray", required=False, default=None,
                               allows_none=True, description="(N,) 正对角或 (N,N) SPD 关节权重"),
                SkillParameter("joint_scales", "np.ndarray", required=False, default=None,
                               allows_none=True, description="(N,) 正有限关节尺度 rad/m"),
                SkillParameter("seed_q", "np.ndarray", required=False, default=None,
                               allows_none=True, description="(N,) 有限附加起点"),
                SkillParameter("include_alternatives", "bool", required=False, default=False,
                               description="false 时 alternatives 必为 []; true 时返回额外有效解"),
                SkillParameter("max_solutions", "int", required=False, default=3,
                               value_range=(1, 10), description="额外解上限，不含最佳解"),
                SkillParameter("large_rotation_correction", "bool", required=False, default=False,
                               description="full_pose 光滑分支使用右雅可比逆"),
                SkillParameter("characteristic_length_m", "float", required=False, default=None,
                               allows_none=True, unit="m", value_range=(1e-12, 1e6),
                               description="可选诊断特征长度"),
            ),
            outputs=IK_OUTPUTS,
            output_semantics=IK_OUTPUT_SEMANTICS,
            units={"target_pose.position": "m", "position_error_m": "m",
                   "orientation_error_rad": "rad", "joint_positions": "rad（revolute）或 m（prismatic）",
                   "elapsed_s": "s", "characteristic_length_m": "m"},
            frame_requirement="target_pose.frame_id 必须严格等于 robot_model.base_frame",
            preconditions=("serial_chain 模型", "target_pose.valid=true", "frame 匹配"),
            unsupported_conditions=(
                "无限位关节", "分支/闭链", "姿态不可达的完备证明", "二级冗余优化",
                "未建模关节与整机耦合/动力学/碰撞安全评估",
            ),
            success_criteria=("仅 CONVERGED 提供有效 joint_positions（经 FK 回代且未静默放宽容差）",
                              "位置误差 <= position_tolerance；full_pose 另需姿态误差 <= orientation_tolerance",
                              "有效解逐关节满足已建模关节静态硬限位（不代表整机动态安全或授权执行）"),
            scope="仅覆盖 robot_model.joints 声明的受控串联链的 position/full-pose 静态数值 IK；"
                  "不评估未建模关节（如对侧臂）、整机动力学、碰撞与任务完成，v1 不执行二级冗余优化。",
            tags=["kinematics", "ik", "dls", "3d"],
            math_formula="e=[e_p;e_o]；J_z=W_x J_ik S W_q^{-1}；z=DLS(J_z,b,λ)；Δq=S W_q^{-1}z；q←clip(q+αΔq)",
            algorithm="多起点加权 DLS + 自适应阻尼 + 回溯；五态汇总、候选评分去重、只读诊断复算。",
            exceptions=("VALIDATION_ERROR: 模型/目标/参数非法", "INTERNAL_ERROR: 未知内部终态"),
            examples=({"inputs": {"target_pose": {"$type": "Pose", "position": [1, 0, 0],
                                                   "orientation": [0, 0, 0, 1], "frame_id": "base"},
                                   "random_starts": 0},
                       "outputs": {"status": "CONVERGED", "converged": True}},),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        params = {name: inputs[name] for name in (
            "mode", "position_tolerance", "orientation_tolerance", "max_iterations", "damping",
            "random_starts", "timeout_s", "task_weights", "joint_weights", "joint_scales",
            "seed_q", "include_alternatives", "max_solutions", "large_rotation_correction",
            "characteristic_length_m", *IK_3D_EXTENSION_KEYS) if name in inputs}
        result, report = inverse_kinematics_3d_with_report(inputs["target_pose"], model, **params)
        if context is not None and hasattr(context, "set"):
            context.set("_last_ik_constraint_report", report)
        return result

    def verify(self, result, context=None):
        status = result.get("status")
        statuses = {STATUS_CONVERGED, "GEOMETRICALLY_UNREACHABLE", "TIMEOUT",
                    "MAX_ITERATIONS", "SINGULAR_STALL"}
        status_ok = status in statuses
        converged = result.get("converged") is True
        q = result.get("joint_positions")
        if status == STATUS_CONVERGED:
            ok = status_ok and converged and q is not None and _finite_array(q)
        else:
            ok = status_ok and not converged and q is None
        return VerificationInfo(bool(ok), {"status_valid": status_ok, "solution_consistent": bool(ok)})


class ComputeJacobian6DSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.compute_jacobian_6d",
            name="Compute Jacobian 6D",
            description="三维串联链 6×N 几何 Jacobian 与归一化奇异性诊断",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(
                _model_spec(),
                SkillParameter("characteristic_length_m", "float", required=False, default=None,
                               allows_none=True, unit="m", value_range=(1e-12, 1e6),
                               description="可选特征长度"),
                SkillParameter("joint_scales", "np.ndarray", required=False, default=None,
                               allows_none=True, description="(N,) 正有限关节尺度"),
                SkillParameter("rank_relative_tolerance", "float", required=False, default=1e-9,
                               value_range=(1e-15, 1.0), description="J_s 相对秩容差"),
                SkillParameter("rank_absolute_tolerance", "float", required=False, default=1e-12,
                               value_range=(1e-15, 1.0), description="J_s 绝对秩容差"),
            ),
            outputs=JAC_OUTPUTS,
            output_semantics=JAC_OUTPUT_SEMANTICS,
            units={"jacobian": "m/rad 或 m/m；Jw 为 rad/rad 或 rad/m",
                   "normalized_jacobian": "dimensionless", "characteristic_length_m": "m"},
            frame_requirement="Jacobian 在 base 系、末端点表达",
            preconditions=("serial_chain 模型", "joint_positions 长度等于 dof"),
            unsupported_conditions=("缺尺度时无法给出 J_s 诊断", "分支/闭链", "动力学"),
            success_criteria=("原始 6×N 矩阵有限", "有尺度时秩/谱/条件数与 J_s 一致"),
            scope="只做几何 Jacobian 与 SVD 诊断，不检查限位/碰撞。",
            tags=["kinematics", "jacobian", "svd", "3d"],
            math_formula="Jv_i=z_i×(p_e−p_i)（revolute）或 z_i（prismatic）；Jw_i=z_i 或 0；J=[Jv;Jw]",
            algorithm="按 FK 关节原点/轴组装 6×N 矩阵；可选 ℓ 与 joint_scales 生成 J_s 并做 SVD。",
            exceptions=("VALIDATION_ERROR: 模型/位形/尺度/容差非法",),
            examples=({"inputs": {"joint_positions": [0, 0, 0]},
                       "outputs": {"jacobian": [[0, 0, 0], [1, 0.5, 0], [0, 0, 0],
                                                [0, 0, 0], [0, 0, 0], [1, 1, 1]]}},),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        params = {name: inputs[name] for name in (
            "characteristic_length_m", "joint_scales", "rank_relative_tolerance",
            "rank_absolute_tolerance") if name in inputs}
        return compute_jacobian_6d(inputs["joint_positions"], model, **params)

    def verify(self, result, context=None):
        J = np.asarray(result.get("jacobian"), dtype=float)
        ok = (J.ndim == 2 and J.shape[0] == 6 and J.size > 0 and np.all(np.isfinite(J))
              and np.asarray(result.get("linear_jacobian")).shape == (3, J.shape[1])
              and np.asarray(result.get("angular_jacobian")).shape == (3, J.shape[1]))
        return VerificationInfo(bool(ok), {"jacobian_6d_outputs": bool(ok)})


class CheckReachability3DSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.kinematics.check_reachability_3d",
            name="Check Reachability 3D",
            description="三维串联链位置/完整位姿可达性（两次独立 IK 与共享几何上界）",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"target_pose": "Pose"},
            parameter_specs=(
                _model_spec(),
                SkillParameter("position_tolerance", "float", required=False,
                               default=DEFAULT_POSITION_TOLERANCE, unit="m", value_range=(1e-12, 1.0)),
                SkillParameter("orientation_tolerance", "float", required=False,
                               default=DEFAULT_ORIENTATION_TOLERANCE, unit="rad", value_range=(1e-12, 1.0)),
                SkillParameter("max_iterations", "int", required=False,
                               default=DEFAULT_MAX_ITERATIONS, value_range=(1, 100000)),
                SkillParameter("random_starts", "int", required=False,
                               default=DEFAULT_RANDOM_STARTS, value_range=(0, 1000)),
                SkillParameter("damping", "float", required=False, default=DEFAULT_DAMPING,
                               value_range=(1e-12, 1e6)),
                SkillParameter("timeout_s", "float", required=False, default=None, allows_none=True,
                               unit="s", value_range=(1e-12, 1e6)),
                SkillParameter("position_timeout_s", "float", required=False, default=None,
                               allows_none=True, unit="s", value_range=(1e-12, 1e6)),
                SkillParameter("task_weights", "np.ndarray", required=False, default=None, allows_none=True),
                SkillParameter("joint_weights", "np.ndarray", required=False, default=None, allows_none=True),
                SkillParameter("joint_scales", "np.ndarray", required=False, default=None, allows_none=True),
                SkillParameter("characteristic_length_m", "float", required=False, default=None,
                               allows_none=True, unit="m", value_range=(1e-12, 1e6)),
            ),
            outputs=REACH_OUTPUTS,
            output_semantics=REACH_OUTPUT_SEMANTICS,
            units={"position_ik_position_error_m": "m", "pose_ik_position_error_m": "m",
                   "pose_ik_orientation_error_rad": "rad", "geometric_bound_m": "m",
                   "geometric_distance_m": "m", "elapsed_s": "s"},
            frame_requirement="target_pose.frame_id 必须严格等于 robot_model.base_frame",
            preconditions=("serial_chain 模型", "target_pose.valid=true", "frame 匹配"),
            unsupported_conditions=("用一个模式结论代替另一模式", "姿态不可达完备证明", "分支/闭链"),
            success_criteria=("独立报告 position/full_pose 状态与证据",
                              "任一分支有效解使 position_reachable=true",
                              "共享几何证明使两者 false"),
            scope="两次独立 IK，共享几何上界与全局截止；不把数值失败当不可达。",
            tags=["kinematics", "reachability", "3d"],
            math_formula="B=Σ‖origin_position_i‖+prismatic 行程+‖t_ee_offset‖；d>B+pos_tol+1e-9 时几何排除",
            algorithm="共享几何检查；position 与 full_pose 独立求解；按证据优先级汇总可达性。",
            exceptions=("VALIDATION_ERROR: 模型/目标/预算/权重非法",),
            examples=({"inputs": {"target_pose": {"$type": "Pose", "position": [2, 0, 0],
                                                   "orientation": [0, 0, 0, 1], "frame_id": "base"},
                                   "random_starts": 0},
                       "outputs": {"position_ik_status": "GEOMETRICALLY_UNREACHABLE",
                                   "pose_ik_status": "GEOMETRICALLY_UNREACHABLE",
                                   "position_reachable": False, "pose_reachable": False}},),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        params = {name: inputs[name] for name in (
            "position_tolerance", "orientation_tolerance", "max_iterations", "random_starts",
            "damping", "timeout_s", "position_timeout_s", "task_weights", "joint_weights",
            "joint_scales", "characteristic_length_m") if name in inputs}
        return check_reachability_3d(inputs["target_pose"], model, **params)

    def verify(self, result, context=None):
        pos_status = result.get("position_ik_status")
        pose_status = result.get("pose_ik_status")
        pos_reach = result.get("position_reachable")
        pose_reach = result.get("pose_reachable")
        pos_evidence = result.get("position_reachability_evidence")
        pose_evidence = result.get("pose_reachability_evidence")
        ok = (pos_status is None or isinstance(pos_status, str)) and \
             (pose_status is None or isinstance(pose_status, str)) and \
             (pos_reach is None or isinstance(pos_reach, (bool, np.bool_))) and \
             (pose_reach is None or isinstance(pose_reach, (bool, np.bool_))) and \
             pos_evidence in ("position_ik_solution", "full_pose_ik_solution",
                              "position_workspace_upper_bound", "none") and \
             pose_evidence in ("pose_ik_solution", "position_workspace_upper_bound", "none")
        if pos_reach is True:
            ok = ok and pos_evidence in ("position_ik_solution", "full_pose_ik_solution")
        if pose_reach is True:
            ok = ok and pose_evidence == "pose_ik_solution"
        return VerificationInfo(bool(ok), {"reachability_3d_contract": bool(ok)})


ALL_3D_SKILL_CLASSES = [
    ForwardKinematics3DSkill, InverseKinematics3DSkill,
    ComputeJacobian6DSkill, CheckReachability3DSkill,
]
