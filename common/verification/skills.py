"""common.verification — 可独立复用的数学验证技能（L1）。

6 个技能只做“检查 + 量化误差”，不修正输入、不执行任务动作：

- ``rotation_matrix_validity``：旋转矩阵合法性（形状/有限/正交/det=+1）；
- ``quaternion_validity``：四元数合法性（形状/有限/非零/单位范数）；
- ``transform_inverse_consistency``：SE(3) 逆变换一致性（T·T⁻¹ 与 I 的误差）；
- ``pose_error``：两个位姿的位置/姿态误差；
- ``fk_ik_residual``：给定关节角时 FK 位姿相对目标位姿的残差（IK 结果回代）；
- ``jacobian_numerical_verification``：解析 Jacobian 与 FK 中心差分 Jacobian 的对照。

实现约定：验证逻辑使用独立 numpy 计算（直接按定义检查），不调用被验证的
转换算法自证；FK/Jacobian 的数值本体复用 ``common.kinematics.core`` 的既有算法。
每个技能都返回显式判定字段（valid/consistent/within_tolerance/matches），
``status=success`` 表示“验证动作完成”，判定结论见 outputs；严格模式可把
数值不一致升级为 ``NUMERICAL_FAILURE`` 错误码。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill,
    Pose,
    RobotModel,
    SkillCategory,
    SkillLevel,
    SkillMetadata,
    SkillParameter,
    ValidationError,
    VerificationInfo,
    VerificationInfo as _VI,
    quat_conjugate,
    quat_multiply,
    quat_to_rotmat,
    rotmat_to_quat,
)
from common.kinematics.core import MODEL_BASE_FRAME, compute_jacobian, forward_kinematics

_ROT_ATOL = 1e-6
_ZERO_EPS = 1e-12
_UNIT_ATOL = 1e-9


def _require_pose(value, name: str) -> Pose:
    if not isinstance(value, Pose):
        raise ValidationError(f"{name} 必须为 Pose 实例", name=name,
                              actual=type(value).__name__)
    return value


def _resolve_model(inputs, context):
    """按优先级取模型：显式输入 > 执行上下文模型。"""
    model = inputs.get("robot_model")
    if model is not None:
        if not isinstance(model, RobotModel):
            raise ValidationError("robot_model 必须为 RobotModel")
        return model
    if context is None or not hasattr(context, "require_model"):
        raise ValidationError("缺少 robot_model，且没有可用的执行上下文模型")
    return context.require_model()


def _finite_array(value, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须为数值数组", name=name,
                              actual=type(value).__name__) from exc
    if array.size == 0:
        raise ValidationError(f"{name} 不能为空数组", name=name)
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} 必须全部为有限值（拒绝 NaN/Inf）", name=name)
    return array


def _frame_alias_ok(frame_a: str, frame_b: str) -> bool:
    aliases = {"base", "world"}
    if frame_a == frame_b:
        return True
    return frame_a in aliases and frame_b in aliases


class RotationMatrixValiditySkill(BaseSkill):
    """旋转矩阵合法性检查（SO(3) 定义，独立 numpy 实现）。"""

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.verification.rotation_matrix_validity",
            name="Rotation Matrix Validity",
            description="按 SO(3) 定义检查 3x3 矩阵：形状/有限性/正交性 det=+1，并量化正交误差",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"matrix": "np.ndarray"},
            parameter_specs=(SkillParameter(
                name="atol", type_name="float", required=False, default=1e-6,
                description="正交性与行列式判定的绝对容差",
                unit="dimensionless", value_range=(1e-12, 1e-1),
                semantic="max|RᵀR−I| <= atol 且 |det(R)−1| <= atol 视为合法旋转",
            ),),
            outputs={"shape_ok": "bool", "finite": "bool", "orthogonal": "bool",
                     "det_positive": "bool", "orthogonal_error": "float",
                     "det": "float", "valid": "bool"},
            tags=("verification", "geometry", "rotation", "validity"),
            units={"atol": "dimensionless", "orthogonal_error": "dimensionless",
                   "det": "dimensionless"},
            output_semantics={
                "valid": "综合判定：shape_ok ∧ finite ∧ orthogonal ∧ det_positive",
                "shape_ok": "输入形状是否恰为 (3,3)",
                "finite": "矩阵元素是否全部为有限值",
                "orthogonal": "max|RᵀR−I| <= atol",
                "det_positive": "|det(R)−1| <= atol（排除镜像/缩放）",
                "orthogonal_error": "max|RᵀR−I|（无关形状/有限性失败时为 NaN 由 codec 转为 null）",
                "det": "det(R)；合法旋转为 +1",
            },
            frame_requirement="纯矩阵检查，无坐标系语义；输入/输出均不绑定 frame",
            scope="只检查 3x3 矩阵是否为合法旋转；不对非法矩阵做 SVD/极分解修正",
            unsupported_conditions=("输入非数值数组", "空数组", "含 NaN/Inf"),
            success_criteria=("返回全部判定字段", "正交误差与 det 数值可直接复算"),
            math_formula="valid ⇔ R ∈ R³ˣ³, RᵀR=I, det(R)=+1；orthogonal_error=max|RᵀR−I|",
            algorithm="按定义直接计算 RᵀR、det(R) 与逐元素最大误差；各检查项分开返回，"
                      "便于定位失败原因",
            exceptions=("VALIDATION_ERROR: 输入无法转为有限数值数组",),
            examples=(
                {"inputs": {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                 "outputs": {"valid": True, "det": 1.0, "orthogonal_error": 0.0}},
                {"inputs": {"matrix": [[1, 0, 0], [0, 2, 0], [0, 0, 1]]},
                 "outputs": {"valid": False, "orthogonal": False}},
            ),
        )

    def execute(self, inputs, context):
        matrix = _finite_array(inputs["matrix"], "matrix")
        atol = float(inputs.get("atol", _ROT_ATOL))
        shape_ok = matrix.shape == (3, 3)
        finite = bool(np.all(np.isfinite(matrix)))
        if shape_ok and finite:
            orthogonal_error = float(np.max(np.abs(matrix.T @ matrix - np.eye(3))))
            det = float(np.linalg.det(matrix))
        else:
            orthogonal_error = float("nan")
            det = float("nan")
        orthogonal = bool(shape_ok and finite and orthogonal_error <= atol)
        det_positive = bool(shape_ok and finite and abs(det - 1.0) <= atol)
        return {
            "shape_ok": shape_ok, "finite": finite, "orthogonal": orthogonal,
            "det_positive": det_positive, "orthogonal_error": orthogonal_error,
            "det": det, "valid": bool(orthogonal and det_positive),
        }

    def verify(self, result, context=None):
        fields_ok = all(name in result for name in (
            "shape_ok", "finite", "orthogonal", "det_positive", "valid"))
        return VerificationInfo(passed=True, checks={
            "fields_present": fields_ok,
            "valid_is_boolean": isinstance(result.get("valid"), bool),
        }, message="检查判定字段完整且 valid 为标准布尔")


class QuaternionValiditySkill(BaseSkill):
    """四元数合法性检查（scalar-last (x,y,z,w)，独立 numpy 实现）。"""

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.verification.quaternion_validity",
            name="Quaternion Validity",
            description="检查四元数 (x,y,z,w)：形状/有限性/非零/单位范数，并返回归一化结果",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"quaternion": "np.ndarray"},
            parameter_specs=(SkillParameter(
                name="atol", type_name="float", required=False, default=1e-6,
                description="单位范数判定的绝对容差",
                unit="dimensionless", value_range=(1e-12, 1e-1),
                semantic="|‖q‖−1| <= atol 视为已单位化",
            ),),
            outputs={"shape_ok": "bool", "finite": "bool", "nonzero": "bool",
                     "unit_norm": "bool", "norm": "float", "normalized": "np.ndarray",
                     "valid": "bool"},
            tags=("verification", "geometry", "quaternion", "validity"),
            units={"atol": "dimensionless", "norm": "dimensionless",
                   "normalized": "dimensionless"},
            output_semantics={
                "valid": "综合判定：shape_ok ∧ finite ∧ nonzero ∧ unit_norm",
                "shape_ok": "输入形状是否恰为 (4,)",
                "finite": "四元数分量是否全部为有限值",
                "nonzero": "‖q‖₂ > eps（零/近零四元数不可表示旋转）",
                "unit_norm": "|‖q‖−1| <= atol",
                "norm": "输入四元数的欧几里得 2-范数",
                "normalized": "q/‖q‖（‖q‖>eps 时），否则为零向量",
            },
            frame_requirement="纯数值检查，无坐标系语义；四元数顺序固定 (x,y,z,w)",
            scope="只检查四元数数值合法性；不判断旋转语义（q 与 −q 等价）",
            unsupported_conditions=("非 4 维", "空数组", "含 NaN/Inf", "零范数"),
            success_criteria=("返回全部判定字段", "normalized 的范数与 1 的误差 <= 1e-9"),
            math_formula="valid ⇔ ‖q‖₂ > eps 且 |‖q‖₂−1| <= atol",
            algorithm="直接计算 ‖q‖₂ 与单位范数偏差；合法时返回 q/‖q‖，零范数返回零向量并标记 invalid",
            exceptions=("VALIDATION_ERROR: 输入无法转为有限数值数组",),
            examples=(
                {"inputs": {"quaternion": [0, 0, 0, 1]},
                 "outputs": {"valid": True, "norm": 1.0, "unit_norm": True}},
                {"inputs": {"quaternion": [0, 0, 0, 2]},
                 "outputs": {"valid": False, "unit_norm": False, "norm": 2.0}},
            ),
        )

    def execute(self, inputs, context):
        quaternion = _finite_array(inputs["quaternion"], "quaternion")
        atol = float(inputs.get("atol", _ROT_ATOL))
        shape_ok = quaternion.shape == (4,)
        finite = bool(np.all(np.isfinite(quaternion)))
        norm = float(np.linalg.norm(quaternion)) if quaternion.size else float("nan")
        nonzero = bool(finite and norm > _ZERO_EPS)
        unit_norm = bool(nonzero and abs(norm - 1.0) <= atol)
        normalized = (quaternion / norm) if nonzero else np.zeros(4)
        return {
            "shape_ok": shape_ok, "finite": finite, "nonzero": nonzero,
            "unit_norm": unit_norm, "norm": norm, "normalized": normalized,
            "valid": bool(shape_ok and finite and nonzero and unit_norm),
        }

    def verify(self, result, context=None):
        required = ("shape_ok", "finite", "nonzero", "unit_norm", "valid")
        return VerificationInfo(passed=True, checks={
            "fields_present": all(name in result for name in required),
            "normalized_is_finite": bool(np.all(np.isfinite(
                np.asarray(result.get("normalized", []), dtype=float)))),
            "valid_is_boolean": isinstance(result.get("valid"), bool),
        }, message="检查判定字段完整且 valid 为标准布尔")


class TransformInverseConsistencySkill(BaseSkill):
    """SE(3) 逆变换一致性验证：T·T⁻¹ 与单位矩阵的误差。"""

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.verification.transform_inverse_consistency",
            name="Transform Inverse Consistency",
            description="验证 SE(3) 齐次变换与其闭式逆的一致性，量化平移/旋转残差",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"transform": "np.ndarray"},
            parameter_specs=(
                SkillParameter(
                    name="atol", type_name="float", required=False, default=1e-9,
                    description="一致性判定的绝对容差",
                    unit="dimensionless", value_range=(1e-15, 1e-2),
                    semantic="T·T⁻¹ 与 I 的最大绝对误差 <= atol 视为一致",
                ),
                SkillParameter(
                    name="strict", type_name="bool", required=False, default=False,
                    description="True 时不一致将抛 NUMERICAL_FAILURE；False 时作为判定结果返回",
                    semantic="失败语义：strict=False 为合法否定判定，strict=True 为执行失败",
                ),
            ),
            outputs={"consistent": "bool", "max_abs_error": "float",
                     "translation_error": "float", "rotation_error": "float",
                     "inverse": "np.ndarray"},
            tags=("verification", "geometry", "se3", "transform", "inverse"),
            units={"max_abs_error": "mixed (rotation dimensionless, translation m)",
                   "translation_error": "m", "rotation_error": "dimensionless",
                   "inverse": "m (translation); rotation dimensionless"},
            output_semantics={
                "consistent": "平移与旋转残差都不超过 atol",
                "max_abs_error": "max(|T·T⁻¹−I|, |T⁻¹·T−I|) 的最大绝对元素误差",
                "translation_error": "|t + R·t_inv|（闭环平移残差，m）",
                "rotation_error": "max|R·R_inv − I|（闭环旋转残差）",
                "inverse": "按 T⁻¹=[[Rᵀ, −Rᵀt],[0,1]] 计算的闭式逆",
            },
            frame_requirement="纯矩阵一致性检查，无 frame 名称依赖；输入 T_target_source、输出其逆",
            scope="只验证 SE(3) 矩阵与其闭式逆的一致性；不验证位姿语义/frame 名称",
            unsupported_conditions=("transform 非 4x4", "最后一行非 [0,0,0,1]",
                                    "旋转块非正交或 det != +1", "含 NaN/Inf"),
            success_criteria=("返回 consistent/max_abs_error/translation_error/rotation_error/inverse",
                              "inverse 为合法 SE(3) 矩阵"),
            math_formula="T⁻¹=[[Rᵀ, −Rᵀt],[0,1]]；consistent ⇔ |t+R·t_inv| <= atol ∧ max|R·R_inv−I| <= atol",
            algorithm="校验输入为 SE(3)（复用 common._validation）；按闭式公式求逆；"
                      "计算 T·T⁻¹ 与 T⁻¹·T 的误差；strict=True 时不一致抛 NUMERICAL_FAILURE",
            exceptions=(
                "VALIDATION_ERROR: transform 非 SE(3)",
                "NUMERICAL_FAILURE: strict=True 且一致性校验失败",
            ),
            examples=(
                {"inputs": {"transform": [[1, 0, 0, 1.0], [0, 1, 0, 2.0],
                                          [0, 0, 1, 3.0], [0, 0, 0, 1]]},
                 "outputs": {"consistent": True, "max_abs_error": 0.0}},
            ),
        )

    def execute(self, inputs, context):
        from common._validation import require_homogeneous_transform
        transform = require_homogeneous_transform(inputs["transform"], "transform")
        atol = float(inputs.get("atol", 1e-9))
        strict = bool(inputs.get("strict", False))
        rotation = transform[:3, :3]
        translation = transform[:3, 3]
        inverse = np.eye(4)
        inverse[:3, :3] = rotation.T
        inverse[:3, 3] = -rotation.T @ translation
        residual = transform @ inverse - np.eye(4)
        inverse_residual = inverse @ transform - np.eye(4)
        max_abs_error = float(max(np.max(np.abs(residual)), np.max(np.abs(inverse_residual))))
        translation_error = float(np.linalg.norm(
            translation + rotation @ inverse[:3, 3]))
        rotation_error = float(np.max(np.abs(rotation @ inverse[:3, :3] - np.eye(3))))
        consistent = bool(translation_error <= atol and rotation_error <= atol
                          and max_abs_error <= atol)
        if strict and not consistent:
            from core import NumericalFailureError
            raise NumericalFailureError(
                "SE(3) 逆变换一致性校验失败（strict=True）",
                skill_id=self.metadata.skill_id, consistent=consistent,
                max_abs_error=max_abs_error, translation_error=translation_error,
                rotation_error=rotation_error, atol=atol,
            )
        return {
            "consistent": consistent, "max_abs_error": max_abs_error,
            "translation_error": translation_error, "rotation_error": rotation_error,
            "inverse": inverse,
        }

    def verify(self, result, context=None):
        inverse = np.asarray(result.get("inverse", []), dtype=float)
        inverse_ok = bool(inverse.shape == (4, 4) and np.all(np.isfinite(inverse)))
        return VerificationInfo(passed=True, checks={
            "inverse_shape_4x4": inverse_ok,
            "consistent_is_boolean": isinstance(result.get("consistent"), bool),
        }, message="检查 inverse 形状与判定类型")


class PoseErrorSkill(BaseSkill):
    """两个 Pose 的位置/姿态误差（位置欧氏距离 + 相对旋转角）。"""

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.verification.pose_error",
            name="Pose Error",
            description="计算两个位姿的位置误差 (m) 与姿态误差 (rad)，并给出容差判定",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"pose_a": "Pose", "pose_b": "Pose"},
            parameter_specs=(
                SkillParameter(
                    name="position_tolerance", type_name="float", required=False,
                    default=1e-6, description="位置误差容差", unit="m",
                    value_range=(1e-12, 1e3),
                ),
                SkillParameter(
                    name="orientation_tolerance", type_name="float", required=False,
                    default=1e-6, description="姿态误差容差", unit="rad",
                    value_range=(1e-12, 3.15),
                ),
            ),
            outputs={"position_error": "float", "orientation_error_rad": "float",
                     "position_ok": "bool", "orientation_ok": "bool",
                     "within_tolerance": "bool", "relative_pose": "Pose"},
            tags=("verification", "geometry", "pose", "error"),
            units={"position_error": "m", "orientation_error_rad": "rad"},
            output_semantics={
                "position_error": "‖pose_a.position − pose_b.position‖₂ (m)",
                "orientation_error_rad": "相对旋转 q_err=q_a*⊗q_b 的旋转角 2·atan2(‖q_err.v‖,|q_err.w|) ∈ [0,π]",
                "position_ok": "position_error <= position_tolerance",
                "orientation_ok": "orientation_error_rad <= orientation_tolerance",
                "within_tolerance": "position_ok ∧ orientation_ok",
                "relative_pose": "T_a⁻¹·T_b 的位姿表示（frame_id 取 pose_a.frame_id）",
            },
            frame_requirement=(
                "两个位姿必须表达在同一 target frame 下才能直接比较；frame_id 相同或"
                "均为 base/world（本库约定两者重合）时允许，否则抛 VALIDATION_ERROR，不做静默换算"
            ),
            scope="只做同一坐标系下两个位姿的误差度量；不做跨 frame 坐标变换",
            unsupported_conditions=("输入不是 Pose", "两者的 frame_id 不匹配", "含 NaN/Inf"),
            success_criteria=("position_error >= 0", "orientation_error_rad ∈ [0, π]",
                              "within_tolerance = position_ok ∧ orientation_ok"),
            math_formula="e_p=‖p_a−p_b‖₂；q_err=q_a*⊗q_b；e_R=2·atan2(‖q_err.v‖, |q_err.w|)",
            algorithm="校验 frame 兼容后直接计算位置差与相对四元数（复用 quat_conjugate/"
                      "quat_multiply），由四元数分量求旋转角，避免 acos 在 0/π 附近的病态",
            exceptions=("VALIDATION_ERROR: 输入不是 Pose 或 frame_id 不匹配",),
            examples=(
                {"inputs": {
                    "pose_a": {"$type": "Pose", "position": [0, 0, 0],
                               "orientation": [0, 0, 0, 1], "frame_id": "base"},
                    "pose_b": {"$type": "Pose", "position": [0.1, 0, 0],
                               "orientation": [0, 0, 0, 1], "frame_id": "base"}},
                 "outputs": {"position_error": 0.1, "orientation_error_rad": 0.0,
                             "within_tolerance": False}},
            ),
        )

    def execute(self, inputs, context):
        pose_a = _require_pose(inputs["pose_a"], "pose_a")
        pose_b = _require_pose(inputs["pose_b"], "pose_b")
        position_tolerance = float(inputs.get("position_tolerance", 1e-6))
        orientation_tolerance = float(inputs.get("orientation_tolerance", 1e-6))
        if not _frame_alias_ok(pose_a.frame_id, pose_b.frame_id):
            raise ValidationError(
                "两个位姿的 frame_id 不匹配，不能直接比较（本技能不做跨 frame 换算）",
                frame_a=pose_a.frame_id, frame_b=pose_b.frame_id)
        position_error = float(np.linalg.norm(pose_a.position - pose_b.position))
        quaternion_error = quat_multiply(
            quat_conjugate(np.asarray(pose_a.orientation, dtype=float)),
            np.asarray(pose_b.orientation, dtype=float))
        vector_norm = float(np.linalg.norm(quaternion_error[:3]))
        angle = 2.0 * float(np.arctan2(vector_norm, abs(float(quaternion_error[3]))))
        relative = pose_a.inverse().to_transform_matrix() @ pose_b.to_transform_matrix()
        relative_pose = Pose.from_transform_matrix(relative, frame_id=pose_a.frame_id)
        position_ok = bool(position_error <= position_tolerance)
        orientation_ok = bool(angle <= orientation_tolerance)
        return {
            "position_error": position_error,
            "orientation_error_rad": angle,
            "position_ok": position_ok,
            "orientation_ok": orientation_ok,
            "within_tolerance": bool(position_ok and orientation_ok),
            "relative_pose": relative_pose,
        }

    def verify(self, result, context=None):
        angle = result.get("orientation_error_rad")
        angle_ok = bool(isinstance(angle, float) and 0.0 <= angle <= np.pi + 1e-9)
        error = result.get("position_error")
        nonneg = bool(isinstance(error, float) and error >= 0.0)
        return VerificationInfo(passed=True, checks={
            "position_error_nonnegative": nonneg,
            "orientation_error_in_range": angle_ok,
            "relative_pose_is_pose": isinstance(result.get("relative_pose"), Pose),
        }, message="检查误差数值范围与输出类型")


class FKIKResidualSkill(BaseSkill):
    """FK/IK 残差：给定关节角，计算 FK 位姿相对目标位姿的残差（IK 回代验证）。

    数学::

        pose_fk = FK(joint_positions)          （基地系）
        position_residual = ‖p_fk − p_target‖₂                  [m]
        orientation_residual = 2·atan2(‖q_err.v‖, |q_err.w|)    [rad]
        q_err = q_fk* ⊗ q_target
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.verification.fk_ik_residual",
            name="FK IK Residual",
            description="计算 FK(joint_positions) 相对目标位姿的位置/姿态残差，用于 IK 结果回代验证",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray", "target_pose": "Pose"},
            parameter_specs=(
                SkillParameter(
                    "robot_model", "RobotModel", required=False, allows_none=True,
                    description="可选显式模型；缺省时使用执行上下文模型",
                    semantic="planar_revolute 串联转动关节模型，dof 与 joint_positions 维度一致",
                ),
                SkillParameter(
                    name="position_tolerance", type_name="float", required=False,
                    default=1e-6, description="位置残差容差", unit="m",
                    value_range=(1e-12, 1e3),
                ),
                SkillParameter(
                    name="orientation_tolerance", type_name="float", required=False,
                    default=1e-6, description="姿态残差容差", unit="rad",
                    value_range=(1e-12, 3.15),
                ),
            ),
            outputs={"position_residual_m": "float", "orientation_residual_rad": "float",
                     "position_ok": "bool", "orientation_ok": "bool",
                     "within_tolerance": "bool", "fk_pose": "Pose"},
            tags=("verification", "kinematics", "fk", "ik", "residual"),
            units={"position_residual_m": "m", "orientation_residual_rad": "rad",
                   "joint_positions": "rad"},
            output_semantics={
                "position_residual_m": "‖FK(q).position − target_pose.position‖₂ (m)",
                "orientation_residual_rad": "FK(q) 与 target_pose 的相对旋转角 ∈ [0,π] (rad)",
                "position_ok": "position_residual_m <= position_tolerance",
                "orientation_ok": "orientation_residual_rad <= orientation_tolerance",
                "within_tolerance": "position_ok ∧ orientation_ok",
                "fk_pose": "由 joint_positions 计算的正运动学末端位姿（frame_id='base'）",
            },
            frame_requirement=(
                "joint_positions 为模型关节角（rad）；target_pose 必须在模型基座系 base 中；"
                "FK 输出固定 frame_id='base'。target_pose.frame_id 必须为 base/world"
            ),
            scope="仅 planar_revolute 模型的位置+姿态残差计算；不求解 IK，不修改关节角",
            unsupported_conditions=("非 planar_revolute 模型", "joint_positions 维度与 dof 不一致",
                                    "target_pose.frame_id 非 base/world", "含 NaN/Inf"),
            success_criteria=("残差字段非负", "position_ok/orientation_ok/within_tolerance 与容差一致",
                              "fk_pose 为有限 Pose"),
            math_formula="e_p=‖p_fk−p_target‖₂；q_err=q_fk*⊗q_target；e_R=2·atan2(‖q_err.v‖,|q_err.w|)",
            algorithm="解析模型后调用 common.kinematics.core.forward_kinematics；"
                      "用四元数相对旋转计算姿态残差；与容差比较得到判定",
            exceptions=("VALIDATION_ERROR: 模型/关节角/target_pose 非法",),
            examples=(
                {"inputs": {"joint_positions": [0.0, 0.0, 0.0],
                            "target_pose": {"$type": "Pose", "position": [0.7, 0.0, 0.0],
                                            "orientation": [0, 0, 0, 1], "frame_id": "base"}},
                 "outputs": {"position_residual_m": 0.0, "within_tolerance": True}},
            ),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        joint_positions = _finite_array(inputs["joint_positions"], "joint_positions")
        target_pose = _require_pose(inputs["target_pose"], "target_pose")
        if target_pose.frame_id not in ("base", "world", MODEL_BASE_FRAME):
            raise ValidationError(
                "target_pose.frame_id 必须为 base/world（本库约定两 frame 重合）",
                frame_id=target_pose.frame_id)
        position_tolerance = float(inputs.get("position_tolerance", 1e-6))
        orientation_tolerance = float(inputs.get("orientation_tolerance", 1e-6))
        fk_pose = forward_kinematics(joint_positions, model)
        position_residual = float(np.linalg.norm(fk_pose.position - target_pose.position))
        quaternion_error = quat_multiply(
            quat_conjugate(np.asarray(fk_pose.orientation, dtype=float)),
            np.asarray(target_pose.orientation, dtype=float))
        vector_norm = float(np.linalg.norm(quaternion_error[:3]))
        orientation_residual = 2.0 * float(np.arctan2(
            vector_norm, abs(float(quaternion_error[3]))))
        position_ok = bool(position_residual <= position_tolerance)
        orientation_ok = bool(orientation_residual <= orientation_tolerance)
        return {
            "position_residual_m": position_residual,
            "orientation_residual_rad": orientation_residual,
            "position_ok": position_ok,
            "orientation_ok": orientation_ok,
            "within_tolerance": bool(position_ok and orientation_ok),
            "fk_pose": fk_pose,
        }

    def verify(self, result, context=None):
        residual = result.get("position_residual_m")
        orientation = result.get("orientation_residual_rad")
        return VerificationInfo(passed=True, checks={
            "position_residual_nonnegative": bool(
                isinstance(residual, float) and residual >= 0.0),
            "orientation_residual_in_range": bool(
                isinstance(orientation, float) and 0.0 <= orientation <= np.pi + 1e-9),
            "fk_pose_is_pose": isinstance(result.get("fk_pose"), Pose),
        }, message="检查残差范围与 FK 输出类型")


class JacobianNumericalVerificationSkill(BaseSkill):
    """Jacobian 数值验证：解析 Jacobian vs FK 中心差分。"""

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.verification.jacobian_numerical_verification",
            name="Jacobian Numerical Verification",
            description="用 FK 中心差分 Jacobian 验证解析 Jacobian（planar_revolute 模型）",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"joint_positions": "np.ndarray"},
            parameter_specs=(
                SkillParameter(
                    "robot_model", "RobotModel", required=False, allows_none=True,
                    description="可选显式模型；缺省时使用执行上下文模型",
                    semantic="planar_revolute 串联转动关节模型，dof 与 joint_positions 维度一致",
                ),
                SkillParameter(
                    name="epsilon", type_name="float", required=False, default=1e-6,
                    description="中心差分步长", unit="rad",
                    value_range=(1e-9, 1e-2),
                ),
                SkillParameter(
                    name="atol", type_name="float", required=False, default=1e-6,
                    description="Jacobian 逐元素最大误差容差",
                    unit="m/rad", value_range=(1e-12, 1e-1),
                ),
            ),
            outputs={"matches": "bool", "max_abs_error": "float",
                     "analytic_jacobian": "np.ndarray", "numerical_jacobian": "np.ndarray",
                     "epsilon": "float"},
            tags=("verification", "kinematics", "jacobian", "numerical"),
            units={"max_abs_error": "m/rad", "epsilon": "rad",
                   "analytic_jacobian": "m/rad", "numerical_jacobian": "m/rad"},
            output_semantics={
                "matches": "max_abs_error <= atol",
                "max_abs_error": "max|J_analytic − J_numerical|",
                "analytic_jacobian": "解析位置 Jacobian (3×dof)，第 2 行恒 0",
                "numerical_jacobian": "FK 位置中心差分 (3×dof)：d p / d qᵢ ≈ (p(q+εeᵢ)−p(q−εeᵢ))/(2ε)",
                "epsilon": "实际使用的差分步长 (rad)",
            },
            frame_requirement="Jacobian 与差分均在模型基座系 base 中计算；输入关节角单位 rad",
            scope="只验证 planar_revolute 位置 Jacobian；不验证姿态/6D 几何雅可比",
            unsupported_conditions=("非 planar_revolute 模型", "joint_positions 维度与 dof 不一致",
                                    "epsilon 超出范围", "含 NaN/Inf"),
            success_criteria=("matches 与 max_abs_error 可直接复算",
                              "两个 Jacobian 形状一致且全有限"),
            math_formula="J_num[:,i]=(p(q+εeᵢ)−p(q−εeᵢ))/(2ε)；matches ⇔ max|J−J_num| <= atol",
            algorithm="解析 Jacobian 复用 common.kinematics.core.compute_jacobian；"
                      "数值 Jacobian 用 core.forward_kinematics 的中心差分；逐元素比较",
            exceptions=("VALIDATION_ERROR: 模型/关节角/步长非法",),
            examples=(
                {"inputs": {"joint_positions": [0.0, 0.0, 0.0]},
                 "outputs": {"matches": True, "max_abs_error": 0.0}},
            ),
        )

    def execute(self, inputs, context):
        model = _resolve_model(inputs, context)
        joint_positions = _finite_array(inputs["joint_positions"], "joint_positions")
        epsilon = float(inputs.get("epsilon", 1e-6))
        atol = float(inputs.get("atol", 1e-6))
        analytic = compute_jacobian(joint_positions, model)
        numerical = np.zeros_like(analytic)
        for index in range(len(joint_positions)):
            step = np.zeros_like(joint_positions)
            step[index] = epsilon
            plus = forward_kinematics(joint_positions + step, model).position
            minus = forward_kinematics(joint_positions - step, model).position
            numerical[:, index] = (plus - minus) / (2.0 * epsilon)
        max_abs_error = float(np.max(np.abs(analytic - numerical)))
        return {
            "matches": bool(max_abs_error <= atol),
            "max_abs_error": max_abs_error,
            "analytic_jacobian": analytic,
            "numerical_jacobian": numerical,
            "epsilon": epsilon,
        }

    def verify(self, result, context=None):
        analytic = np.asarray(result.get("analytic_jacobian", []), dtype=float)
        numerical = np.asarray(result.get("numerical_jacobian", []), dtype=float)
        return VerificationInfo(passed=True, checks={
            "analytic_shape_3xdof": analytic.ndim == 2 and analytic.shape[0] == 3,
            "same_shape": analytic.shape == numerical.shape,
            "finite": bool(analytic.size and np.all(np.isfinite(analytic))
                           and np.all(np.isfinite(numerical))),
        }, message="检查解析/数值 Jacobian 形状与有限性")
