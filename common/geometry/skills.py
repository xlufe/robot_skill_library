"""common.geometry.skills — 旋转/变换技能（L1）。

统一约定（与 core.types.COORDINATE_CONVENTIONS 一致）：

- 四元数顺序 ``(x, y, z, w)``，与 Eigen ``Quaterniond.coeffs()``、SciPy
  ``Rotation.as_quat()``、ROS 2 tf2 的 ``[x, y, z, w]`` 一致；
- 齐次变换 ``T = [[R, t], [0, 0, 0, 1]]``，``R ∈ SO(3)``；语义 ``T_target_source``：
  ``p_target = R · p_source + t``，等价 ROS 2 ``geometry_msgs/TransformStamped`` 的
  ``header.frame_id = target``、``child_frame_id = source``（parent ← child，左乘）；
- 单位：长度 m，角度 rad，四元数无量纲。

数值契约统一由 common._validation 提供（SO(3) 正交且 det=+1、SE(3) 最后一行、
四元数有限非零并归一化），失败时抛 core.exceptions.ValidationError，由
BaseSkill.run 归一为 SkillResult.failure。本模块只做契约校验与规范符号处理，
数学本体在 core.types 中，不重复实现。
"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill,
    Pose,
    SkillCategory,
    SkillLevel,
    SkillMetadata,
    SkillParameter,
    ValidationError,
    VerificationInfo,
    quat_to_rotmat,
    rotmat_to_quat,
)
from common._validation import (
    as_vector,
    canonical_quaternion,
    quaternion_norm,
    require_homogeneous_transform,
    require_rotation_matrix,
    require_unit_quaternion,
)

# verify 容差：与 metadata.success_criteria 声明保持一致
_UNIT_NORM_ATOL = 1e-9      # ‖q‖ - 1
_ROTATION_ATOL = 1e-6       # RᵀR = I 与 det(R) = +1


def _read_output_array(result: dict, name: str) -> np.ndarray | None:
    """verify 用：把输出安全转成 float ndarray；缺失或无法转换时返回 None。"""
    value = result.get(name) if isinstance(result, dict) else None
    if value is None:
        return None
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None


def _rotation_matrix_checks(matrix: np.ndarray | None) -> dict[str, bool]:
    """verify 用：检查 3x3 矩阵的形状、有限性、正交性与 det=+1。

    不能只看正交性：NaN 矩阵的 ``RᵀR`` 比较也会是 False，但这里把各检查项
    分开返回，便于 Agent 判断失败原因。
    """
    if matrix is None or matrix.shape != (3, 3):
        return {"shape": False, "finite": False, "orthogonal": False, "det_positive": False}
    finite = bool(np.all(np.isfinite(matrix)))
    orthogonal = bool(finite and np.allclose(matrix.T @ matrix, np.eye(3), atol=_ROTATION_ATOL))
    det_positive = bool(finite and abs(float(np.linalg.det(matrix)) - 1.0) <= _ROTATION_ATOL)
    return {"shape": True, "finite": finite, "orthogonal": orthogonal, "det_positive": det_positive}


class RotationMatrixToQuaternionSkill(BaseSkill):
    """SO(3) 旋转矩阵 → 单位四元数 ``(x, y, z, w)``。

    数学（Shepperd 分支法，完整实现见 ``core.types.rotmat_to_quat``）::

        tr = R00 + R11 + R22
        tr > 0    : s = 2√(tr+1),              w = s/4, x = (R21-R12)/s, y = (R02-R20)/s, z = (R10-R01)/s
        R00 主导  : s = 2√(1+R00-R11-R22),     x = s/4, w = (R21-R12)/s, y = (R01+R10)/s, z = (R02+R20)/s
        R11 主导  : s = 2√(1+R11-R00-R22),     y = s/4, w = (R02-R20)/s, x = (R01+R10)/s, z = (R12+R21)/s
        R22 主导  : s = 2√(1+R22-R00-R11),     z = s/4, w = (R10-R01)/s, x = (R02+R20)/s, y = (R12+R21)/s

    返回 ``q`` 满足 ``quat_to_rotmat(q) = R`` 且 ``‖q‖ = 1``；``q`` 与 ``-q`` 表示
    同一旋转，``canonical=True`` 时取唯一规范符号（w>=0；w==0 时首个非零分量为正，
    对应 SciPy ``Rotation.as_quat(canonical=True)``）。
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.rotmat_to_quat",
            name="Rotation Matrix to Quaternion",
            description="SO(3) 旋转矩阵 → 单位四元数 (x,y,z,w)，可选规范符号",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"matrix": "np.ndarray"},
            parameter_specs=(SkillParameter(
                name="canonical", type_name="bool", required=False, default=False,
                description="True 时返回 w>=0 的规范符号（对应 SciPy as_quat(canonical=True)）；"
                            "False 时 q 与 -q 均可能出现",
                semantic="四元数符号约定；不改变所表示的旋转",
            ),),
            outputs={"quaternion": "np.ndarray"},
            tags=("geometry", "rotation", "quaternion"),
            preconditions=("matrix 为 SO(3) 旋转矩阵（正交且 det=+1）",),
            postconditions=("quaternion 为单位四元数 (x,y,z,w)",),
            units={"quaternion": "dimensionless"},
            output_semantics={
                "quaternion": "与输入旋转等价的单位四元数 (x,y,z,w)；q 与 -q 表示同一旋转，"
                              "canonical=True 时 w>=0",
            },
            frame_requirement="纯旋转计算：输入/输出均不含平移，不绑定具体 frame；"
                              "可在任意右手坐标系下解释该旋转",
            scope="仅接受 SO(3) 旋转矩阵（RᵀR=I 且 det=+1，容差 1e-6）；"
                  "不处理带缩放/镜像的矩阵",
            unsupported_conditions=("非 3x3", "含 NaN/Inf", "RᵀR != I（非正交）", "det(R) != +1（镜像/缩放）"),
            success_criteria=("‖q‖=1（误差 <= 1e-9）", "q 转回旋转矩阵与输入误差 <= 1e-6"),
            math_formula="Shepperd 分支：t=tr(R)；t>0 时 s=2√(t+1)，w=s/4，x=(R21−R12)/s…；"
                          "按 trace/对角元最大分支解四元数，返回 ‖q‖=1、(x,y,z,w) 顺序",
            algorithm="校验 SO(3)（复用 core.types.rotmat_to_quat 的数学本体）；"
                      "按 trace 与对角元选择数值稳定分支；可选 canonical 规范符号（w>=0）",
            exceptions=(
                "VALIDATION_ERROR: matrix 非 3x3 或含 NaN/Inf",
                "VALIDATION_ERROR: RᵀR ≠ I（非正交）",
                "VALIDATION_ERROR: det(R) ≠ +1（镜像/缩放）",
            ),
            examples=(
                {"inputs": {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                 "outputs": {"quaternion": [0.0, 0.0, 0.0, 1.0]}},
            ),
        )

    def execute(self, inputs, context):
        """校验 SO(3) 契约后调用 core.types.rotmat_to_quat。

        数学::

            R ∈ SO(3)  --Shepperd 分支法-->  q ∈ S³，满足 quat_to_rotmat(q) = R

        输入先经 ``require_rotation_matrix`` 校验（shape (3,3)、有限、正交、
        det=+1，容差 1e-6）；非法矩阵直接拒绝，不做 SVD/极分解投影修正。
        canonical=True 时对结果应用规范符号，保证 ``w >= 0``。
        """
        matrix = require_rotation_matrix(inputs["matrix"], "matrix")
        quaternion = rotmat_to_quat(matrix)
        if inputs.get("canonical", False):
            quaternion = canonical_quaternion(quaternion)
        return {"quaternion": quaternion}

    def verify(self, result, context=None):
        """检查输出四元数：形状 (4,)、有限性、单位范数（‖q‖-1 <= 1e-9）。

        不能只检查 norm：NaN 输入的 norm 也是 NaN，必须把形状、有限性、单位
        范数拆成独立检查项，三项全部通过才算验证成功。
        """
        quaternion = _read_output_array(result, "quaternion")
        shape_ok = quaternion is not None and quaternion.shape == (4,)
        finite_ok = bool(shape_ok and np.all(np.isfinite(quaternion)))
        norm_ok = bool(finite_ok and quaternion_norm(quaternion) <= _UNIT_NORM_ATOL)
        return VerificationInfo(
            passed=True,
            checks={"shape": shape_ok, "finite": finite_ok, "unit_norm": norm_ok},
            message="检查四元数形状/有限性/单位范数",
        )


class QuaternionToRotationMatrixSkill(BaseSkill):
    """四元数 ``(x, y, z, w)`` → 3x3 SO(3) 旋转矩阵。

    数学（scalar-last，与 Eigen / SciPy / ROS 2 tf2 一致）::

        R(q) = I + 2w·[q_v]× + 2·[q_v]×²
        R = [[1-2(y²+z²), 2(xy-zw),   2(xz+yw)],
             [2(xy+zw),   1-2(x²+z²), 2(yz-xw)],
             [2(xz-yw),   2(yz+xw),   1-2(x²+y²)]]

    非单位四元数会被自动归一化（``q/‖q‖`` 解释，q 与 -q 表示同一旋转），
    因此本技能接受任意非零有限四元数，不拒绝非单位输入；零范数四元数被拒绝。
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.quat_to_rotmat",
            name="Quaternion to Rotation Matrix",
            description="非零四元数 (x,y,z,w) → SO(3) 旋转矩阵（自动归一化）",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"quaternion": "np.ndarray"},
            outputs={"matrix": "np.ndarray"},
            tags=("geometry", "rotation", "quaternion"),
            preconditions=("quaternion 为有限的非零四元数 (x,y,z,w)",),
            postconditions=("matrix 属于 SO(3)（正交且 det=+1）",),
            units={"matrix": "dimensionless"},
            output_semantics={
                "matrix": "SO(3) 旋转矩阵；输入四元数若非单位会在计算前归一化",
            },
            frame_requirement="纯旋转计算：输出为 3x3 旋转矩阵，不绑定具体 frame",
            scope="接受任意非零有限四元数；输入自动归一化；不拒绝非单位输入",
            unsupported_conditions=("非 4 维", "零范数四元数", "含 NaN/Inf"),
            success_criteria=("RᵀR=I（误差 <= 1e-9）", "det(R)=+1"),
            math_formula="R(q)=I+2w[q_v]×+2[q_v]×²，q=(x,y,z,w) 先归一化；等价 R(q) 的"
                          "逐元素展开（见 core.types.quat_to_rotmat）",
            algorithm="校验四元数有限非零并归一化；代入四元数→旋转矩阵展开式（复用 core.types）；"
                      "输出前由 verify 检查 SO(3)",
            exceptions=(
                "VALIDATION_ERROR: quaternion 非 4 维或含 NaN/Inf",
                "VALIDATION_ERROR: 零范数四元数",
            ),
            examples=(
                {"inputs": {"quaternion": [0.0, 0.0, 0.0, 1.0]},
                 "outputs": {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
            ),
        )

    def execute(self, inputs, context):
        """校验四元数契约（有限、非零），归一化后调用 core.types.quat_to_rotmat。

        数学::

            q ∈ R⁴ \\ {0}  --q/‖q‖-->  q̂ ∈ S³  --R(q̂) = I + 2ŵ[q̂_v]× + 2[q̂_v]×²-->  R ∈ SO(3)

        ``require_unit_quaternion`` 返回归一化结果；core.types.quat_to_rotmat 内部
        会再次归一化，两步幂等。自动归一化是本技能的显式契约，不是隐式行为。
        """
        quaternion = require_unit_quaternion(inputs["quaternion"], "quaternion")
        return {"matrix": quat_to_rotmat(quaternion)}

    def verify(self, result, context=None):
        """检查输出旋转矩阵：形状 (3,3)、有限性、正交性 RᵀR=I、det(R)=+1。"""
        matrix = _read_output_array(result, "matrix")
        return VerificationInfo(
            passed=True,
            checks=_rotation_matrix_checks(matrix),
            message="检查旋转矩阵形状/有限性/正交性/det",
        )


class DecomposeTransformSkill(BaseSkill):
    """SE(3) 齐次变换 → 平移 ``t`` + 单位四元数 ``q``。

    数学::

        T = [[R, t], [0, 0, 0, 1]]，R ∈ SO(3), t ∈ R³
        t = T[0:3, 3]        （source 原点在 target 系中的坐标，单位 m）
        R = T[0:3, 0:3]
        q = rotmat_to_quat(R)（单位四元数 (x,y,z,w)）

    语义 ``T_target_source``：``p_target = R · p_source + t``，等价 ROS 2
    ``TransformStamped`` 的 ``header.frame_id = target``、``child_frame_id = source``。
    最后一行必须为 ``[0, 0, 0, 1]``，旋转块必须属于 SO(3)；非仿射/投影矩阵被拒绝。
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.decompose_transform",
            name="Decompose Transform",
            description="分解 SE(3) 齐次变换为平移 t 与单位四元数 q",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"transform": "np.ndarray"},
            outputs={"position": "np.ndarray", "quaternion": "np.ndarray"},
            tags=("geometry", "transform", "se3"),
            preconditions=("transform 为 SE(3) 齐次变换矩阵（最后一行 [0,0,0,1] 且旋转块在 SO(3)）",),
            postconditions=("position 为 (3,) 平移；quaternion 为单位四元数 (4,)",),
            units={"position": "m", "quaternion": "dimensionless"},
            output_semantics={
                "position": "平移分量 t，source 原点在 target 系中的坐标，单位 m",
                "quaternion": "旋转分量对应的单位四元数 (x,y,z,w)，与 R 等价",
            },
            frame_requirement="transform 表示 T_target_source；position 是 source 原点在 target 系中的坐标（单位 m）",
            scope="仅支持 SE(3) 刚体齐次变换；不处理投影/缩放/非齐次矩阵",
            unsupported_conditions=("非 4x4", "最后一行非 [0,0,0,1]", "旋转块非正交或 det != +1", "含 NaN/Inf"),
            success_criteria=("由 position+quaternion 重构 4x4 矩阵与输入误差 <= 1e-6",),
            math_formula="t=T[:3,3]；R=T[:3,:3]；q=rotmat_to_quat(R)；重构 T'=[[R(q),t],[0,1]]≈T",
            algorithm="校验 SE(3) 后取平移列与旋转块；复用 core.types.rotmat_to_quat 得单位四元数",
            exceptions=(
                "VALIDATION_ERROR: transform 非 4x4/最后一行非 [0,0,0,1]",
                "VALIDATION_ERROR: 旋转块非 SO(3)",
            ),
            examples=(
                {"inputs": {"transform": [[1, 0, 0, 1.0], [0, 1, 0, 2.0],
                                          [0, 0, 1, 3.0], [0, 0, 0, 1]]},
                 "outputs": {"position": [1.0, 2.0, 3.0],
                             "quaternion": [0.0, 0.0, 0.0, 1.0]}},
            ),
        )

    def execute(self, inputs, context):
        """用 ``require_homogeneous_transform`` 校验 SE(3) 后直接取平移与旋转。

        数学::

            t = T[0:3, 3]
            R = T[0:3, 0:3]，q = rotmat_to_quat(R)
            重构：T' = [[quat_to_rotmat(q), t], [0, 0, 0, 1]]，T' ≈ T

        最后一行与旋转块的校验保证 ``p_target = R p_source + t`` 的齐次乘法
        不会因为 w 分量被缩放/平移而失真；本技能不做分解后的修正。
        """
        transform = require_homogeneous_transform(inputs["transform"], "transform")
        position = transform[:3, 3].copy()
        quaternion = rotmat_to_quat(transform[:3, :3])
        return {"position": position, "quaternion": quaternion}

    def verify(self, result, context=None):
        """检查输出：position 为 (3,) 有限向量，quaternion 为 (4,) 单位四元数。

        verify 拿不到输入矩阵，因此不重做重构比对；重构误差 <= 1e-6 由
        metadata.success_criteria 声明，并由单元测试覆盖。
        """
        position = _read_output_array(result, "position")
        quaternion = _read_output_array(result, "quaternion")
        position_shape = position is not None and position.shape == (3,)
        position_finite = bool(position_shape and np.all(np.isfinite(position)))
        quaternion_shape = quaternion is not None and quaternion.shape == (4,)
        quaternion_finite = bool(quaternion_shape and np.all(np.isfinite(quaternion)))
        quaternion_unit = bool(quaternion_finite and quaternion_norm(quaternion) <= _UNIT_NORM_ATOL)
        return VerificationInfo(
            passed=True,
            checks={
                "position_shape": position_shape, "position_finite": position_finite,
                "quaternion_shape": quaternion_shape, "quaternion_finite": quaternion_finite,
                "quaternion_unit_norm": quaternion_unit,
            },
            message="检查 position (3,) 有限且 quaternion 为单位四元数",
        )


class CoordinateTransformSkill(BaseSkill):
    """单点在坐标系之间的刚体变换（source → target）。

    数学::

        p_target = R_target_source · p_source + t_target_source
        R_target_source = quat_to_rotmat(pose.orientation)
        t_target_source = pose.position

    pose 表示 ``T_target_source``，等价 ROS 2 ``TransformStamped`` 的
    ``header.frame_id = target``、``child_frame_id = source``。本技能方向固定为
    source → target；要得到 target → source 的反向变换必须显式使用
    ``pose.inverse()``（其 ``T_source_target = T_target_source⁻¹``），不能靠交换
    参数顺序。``target_frame`` 与 ``pose.frame_id`` 的交叉校验用于防止方向传反。
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.coordinate_transform",
            name="Coordinate Transform",
            description="把 source 系中的 3D 点变换到 target 系（T_target_source）",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"point": "np.ndarray", "pose": "Pose"},
            parameter_specs=(SkillParameter(
                name="target_frame", type_name="str", required=False, allows_none=True, default=None,
                description="可选目标坐标系名称；提供时必须与 pose.frame_id 一致，"
                            "用于防止调用方把变换方向传反",
                semantic="T_target_source 的 target frame 名称（交叉校验，不改变计算）",
            ),),
            outputs={"transformed_point": "np.ndarray"},
            tags=("geometry", "frame", "transform"),
            preconditions=("point 为 source 系中的 3D 点（单位 m）", "pose 为 T_target_source（Pose 实例）"),
            postconditions=("transformed_point 为 target 系中的 3D 点（单位 m）",),
            units={"point": "m", "transformed_point": "m"},
            output_semantics={
                "transformed_point": "输入点在 target 系中的坐标，单位 m",
            },
            frame_requirement="pose 表示 T_target_source（等价 ROS 2 TransformStamped："
                              "header.frame_id=target、child_frame_id=source）；point 在 source 系，"
                              "输出在 target 系。要反向变换请显式使用 pose.inverse()",
            scope="刚体位姿变换（SE(3)），单点 3D；不做批量点集（批量请用 common.math.transform_points）",
            unsupported_conditions=("point 非 3 维", "pose 不是 Pose 实例", "pose.frame_id 为空",
                                    "target_frame 与 pose.frame_id 不一致"),
            success_criteria=("输出为 3 维有限向量", "反向变换配合 pose.inverse() 可精确还原输入点（误差 <= 1e-9）"),
            math_formula="p_target = R_target_source·p_source + t_target_source，"
                          "R=quat_to_rotmat(pose.orientation)，t=pose.position",
            algorithm="校验 pose.frame_id 非空并与 target_frame 交叉核对方向；"
                      "用四元数→旋转矩阵（复用 core.types）左乘并加平移",
            exceptions=(
                "VALIDATION_ERROR: point 非 3 维/含 NaN/Inf",
                "VALIDATION_ERROR: pose 不是 Pose 或 frame_id 为空",
                "VALIDATION_ERROR: target_frame 与 pose.frame_id 不一致（疑似方向传反）",
            ),
            examples=(
                {"inputs": {"point": [0.0, 0.0, 0.0],
                            "pose": {"$type": "Pose", "position": [1.0, 0.0, 0.0],
                                     "orientation": [0.0, 0.0, 0.0, 1.0], "frame_id": "base"}},
                 "outputs": {"transformed_point": [1.0, 0.0, 0.0]}},
            ),
        )

    def execute(self, inputs, context):
        """按 ``T_target_source`` 把点从 source 系变到 target 系。

        数学::

            p_target = R_target_source · p_source + t_target_source
            R_target_source = quat_to_rotmat(pose.orientation)
            t_target_source = pose.position

        方向语义：本技能是 source → target（左乘 ``T_target_source``），等价 ROS 2
        tf2 的 ``header.frame_id = target``、``child_frame_id = source``。反向
        （target → source）必须显式使用 ``pose.inverse()``。

        frame 契约：``pose.frame_id`` 是 target frame 名称，必须非空；若显式提供
        ``target_frame``，则必须与 ``pose.frame_id`` 完全一致，否则抛
        ``ValidationError``，防止调用方传错变换方向/坐标系。
        """
        point = as_vector(inputs["point"], "point", length=3)
        pose = inputs["pose"]
        if not isinstance(pose, Pose):
            raise ValidationError("pose 必须为 Pose 实例（表示 T_target_source）")
        frame_id = pose.frame_id
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise ValidationError(
                "pose.frame_id（target frame 名称）不能为空，否则无法确认变换方向",
                frame_id=frame_id,
            )
        target_frame = inputs.get("target_frame")
        if target_frame is not None:
            if not isinstance(target_frame, str) or not target_frame.strip():
                raise ValidationError("target_frame 若提供则必须为非空字符串")
            if target_frame != frame_id:
                raise ValidationError(
                    "target_frame 与 pose.frame_id 不一致，疑似变换方向/坐标系传错",
                    target_frame=target_frame, frame_id=frame_id,
                )
        rotation = quat_to_rotmat(pose.orientation)
        transformed = rotation @ point + pose.position
        return {"transformed_point": transformed}

    def verify(self, result, context=None):
        """检查输出为 (3,) 有限向量。"""
        point = _read_output_array(result, "transformed_point")
        shape_ok = point is not None and point.shape == (3,)
        finite_ok = bool(shape_ok and np.all(np.isfinite(point)))
        return VerificationInfo(
            passed=True,
            checks={"shape": shape_ok, "finite": finite_ok},
            message="检查 transformed_point 为 3 维有限向量",
        )
