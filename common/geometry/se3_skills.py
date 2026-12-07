"""common.geometry.se3_skills — SE(3) 位姿/变换组合、求逆与位姿-矩阵转换技能（L1）。

统一约定（与 core.types.COORDINATE_CONVENTIONS / common.geometry 其余技能一致）：

- 齐次变换 ``T = [[R, t], [0, 0, 0, 1]]``，``R ∈ SO(3)``；语义 ``T_target_source``：
  ``p_target = R · p_source + t``，等价 ROS 2 ``TransformStamped`` 的
  ``header.frame_id = target``、``child_frame_id = source``（parent ← child，左乘）；
- ``Pose`` 表示 ``T_target_source``：``position = t``（m）、``orientation`` 为单位
  四元数 ``(x, y, z, w)``（无量纲），``frame_id`` 记录 target frame 名称；
- 单位：长度 m，角度 rad，四元数无量纲。

数学本体复用 ``core.types``（``Pose.to_transform_matrix`` / ``Pose.from_transform_matrix``
/ ``Pose.inverse`` / ``quat_multiply``），本模块只做契约校验、链式组合语义与错误归一，
不重复实现四元数/旋转矩阵转换。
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
    quat_multiply,
    quat_to_rotmat,
    rotmat_to_quat,
)
from common._validation import require_homogeneous_transform

_MAX_CHAIN = 256
_ROTATION_ATOL = 1e-6
_UNIT_NORM_ATOL = 1e-9


def _as_pose(value, name: str = "pose") -> Pose:
    """校验输入为 Pose 实例；Pose 构造时已保证 position/quaternion 有限且单位化。"""
    if not isinstance(value, Pose):
        raise ValidationError(f"{name} 必须为 Pose 实例", name=name,
                              actual=type(value).__name__)
    return value


def _require_pose_frame(pose: Pose, name: str) -> None:
    if not isinstance(pose.frame_id, str) or not pose.frame_id.strip():
        raise ValidationError(f"{name}.frame_id 不能为空（无法确认变换方向）", name=name)


def _as_transform_chain(value, name: str = "transforms") -> np.ndarray:
    """校验变换链：接受 (4,4) 单个或 (N,4,4) 多个，返回 (N,4,4)。"""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须为数值数组", name=name,
                              actual=type(value).__name__) from exc
    if array.ndim == 2:
        array = array[None, :, :]
    if array.ndim != 3 or array.shape[1:] != (4, 4):
        raise ValidationError(f"{name} 必须为 (4,4) 或 (N,4,4) 数组", name=name,
                              shape=array.shape)
    if array.shape[0] == 0:
        raise ValidationError(f"{name} 不能为空", name=name, shape=array.shape)
    if array.shape[0] > _MAX_CHAIN:
        raise ValidationError(f"{name} 链长不能超过 {_MAX_CHAIN}", name=name,
                              chain_length=int(array.shape[0]),
                              error_code="OUT_OF_RANGE")
    return np.stack([require_homogeneous_transform(item, f"{name}[{index}]")
                     for index, item in enumerate(array)])


def _chain_product(chain: np.ndarray) -> np.ndarray:
    """按“先应用第一个”的语义组合：result = T_last @ ... @ T_first。"""
    result = np.eye(4)
    for transform in chain:
        result = transform @ result
    return result


def _transform_checks(transform: np.ndarray | None) -> dict[str, bool]:
    if transform is None or transform.shape != (4, 4):
        return {"shape_4x4": False, "finite": False, "last_row": False,
                "orthogonal": False, "det_positive": False}
    finite = bool(np.all(np.isfinite(transform)))
    last_row = bool(finite and np.allclose(
        transform[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=_ROTATION_ATOL))
    rotation = transform[:3, :3]
    orthogonal = bool(finite and np.allclose(
        rotation.T @ rotation, np.eye(3), atol=_ROTATION_ATOL))
    det_positive = bool(finite and abs(float(np.linalg.det(rotation)) - 1.0) <= _ROTATION_ATOL)
    return {"shape_4x4": True, "finite": finite, "last_row": last_row,
            "orthogonal": orthogonal, "det_positive": det_positive}


def _pose_checks(pose) -> dict[str, bool]:
    if not isinstance(pose, Pose):
        return {"is_pose": False, "finite": False, "unit_quaternion": False}
    finite = bool(np.all(np.isfinite(pose.position))
                  and np.all(np.isfinite(pose.orientation)))
    unit = bool(finite and abs(float(np.linalg.norm(pose.orientation)) - 1.0)
                <= _UNIT_NORM_ATOL)
    return {"is_pose": True, "finite": finite, "unit_quaternion": unit}


_SE3_CONVENTIONS = (
    "T = [[R, t], [0, 0, 0, 1]] 为 T_target_source（p_target = R·p_source + t），"
    "等价 ROS 2 TransformStamped（header.frame_id=target, child_frame_id=source）"
)


class PoseComposeSkill(BaseSkill):
    """组合两个刚体位姿：T_A_C = T_A_B ∘ T_B_C。

    数学::

        pose_a = T_A_B = [[R_a, t_a], [0, 1]]
        pose_b = T_B_C = [[R_b, t_b], [0, 1]]
        T_A_C  = T_A_B · T_B_C = [[R_a·R_b, R_a·t_b + t_a], [0, 1]]
        q_A_C  = q_a ⊗ q_b   （与 R_a·R_b 等价，四元数乘法复用 quat_multiply）
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.pose_compose",
            name="Pose Compose",
            description="组合两个 SE(3) 位姿：T_A_C = T_A_B ∘ T_B_C，输出 Pose",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"pose_a": "Pose", "pose_b": "Pose"},
            outputs={"pose": "Pose"},
            tags=("geometry", "se3", "pose", "compose"),
            units={"pose": "m (position); dimensionless (quaternion)"},
            output_semantics={
                "pose": "组合后的位姿 T_A_C=Pose：position 为 C 原点在 A 系中的坐标 (m)，"
                        "orientation 为 (x,y,z,w) 单位四元数；frame_id 继承 pose_a.frame_id",
            },
            frame_requirement=(
                "pose_a = T_A_B、pose_b = T_B_C；结果 T_A_C 的 frame_id = pose_a.frame_id。"
                "Pose 只携带 target frame 名称，B 系名称不单独存储：调用方须保证 pose_b "
                "确实是同一 B 系下的 T_B_C，链式组合可用 transform_compose 显式传递矩阵"
            ),
            scope="SE(3) 刚体位姿组合（两个已知位姿）；纯数学计算，不访问 ROS TF/坐标树",
            unsupported_conditions=(
                "输入不是 Pose 实例", "pose_a.frame_id 或 pose_b.frame_id 为空",
                "position 含 NaN/Inf", "四元数零范数",
            ),
            success_criteria=(
                "输出 Pose 的四元数为单位四元数（误差 <= 1e-9）",
                "组合矩阵与 T_a·T_b 逐元素一致（误差 <= 1e-9）",
            ),
            math_formula="T_A_C = T_A_B·T_B_C = [[R_a·R_b, R_a·t_b+t_a], [0,1]]; q_A_C = q_a⊗q_b"
                          "（R_a,R_b ∈ SO(3); t_a,t_b ∈ R³; q ∈ S³ 且顺序 (x,y,z,w)）",
            algorithm="将两个 Pose 转为 4x4 矩阵（core.types.Pose.to_transform_matrix），"
                      "矩阵相乘后由 Pose.from_transform_matrix 还原位姿（复用 rotmat_to_quat），"
                      "frame_id 取 pose_a.frame_id",
            exceptions=(
                "VALIDATION_ERROR: 输入不是 Pose",
                "VALIDATION_ERROR: pose_a.frame_id 或 pose_b.frame_id 为空（无法确认变换方向）",
            ),
            examples=(
                {"inputs": {
                    "pose_a": {"$type": "Pose", "position": [1.0, 0.0, 0.0],
                               "orientation": [0.0, 0.0, 0.0, 1.0], "frame_id": "base"},
                    "pose_b": {"$type": "Pose", "position": [0.0, 2.0, 0.0],
                               "orientation": [0.0, 0.0, 0.7071067811865476, 0.7071067811865476],
                               "frame_id": "camera"}},
                 "outputs": {"pose": {"$type": "Pose", "position": [1.0, 2.0, 0.0],
                                      "orientation": [0.0, 0.0, 0.7071067811865476,
                                                      0.7071067811865476],
                                      "frame_id": "base"}}},
            ),
        )

    def execute(self, inputs, context):
        pose_a = _as_pose(inputs["pose_a"], "pose_a")
        pose_b = _as_pose(inputs["pose_b"], "pose_b")
        _require_pose_frame(pose_a, "pose_a")
        _require_pose_frame(pose_b, "pose_b")
        composed = pose_a.to_transform_matrix() @ pose_b.to_transform_matrix()
        rotation = composed[:3, :3]
        # 双精度矩阵乘法的正交性误差远小于 1e-6；仍显式复用 core 的 rotmat_to_quat 进行校验
        quaternion = rotmat_to_quat(rotation)
        return {"pose": Pose(composed[:3, 3], quaternion, pose_a.frame_id)}

    def verify(self, result, context=None):
        return VerificationInfo(passed=True, checks=_pose_checks(result.get("pose")),
                                message="检查输出为有限位姿且四元数为单位范数")


class PoseInverseSkill(BaseSkill):
    """位姿求逆：T_source_target = (T_target_source)⁻¹。

    数学::

        T = [[R, t], [0, 1]]  ⇒  T⁻¹ = [[Rᵀ, −Rᵀ·t], [0, 1]]
        q⁻¹ = q*（单位四元数共轭，等价 Rᵀ）

    复用 ``core.types.Pose.inverse()``（数学本体不在本技能重复实现）。
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.pose_inverse",
            name="Pose Inverse",
            description="求 SE(3) 位姿的逆变换：T_source_target = T_target_source⁻¹",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"pose": "Pose"},
            parameter_specs=(SkillParameter(
                name="source_frame", type_name="str", required=False, default=None,
                allows_none=True,
                description="逆变换的 target frame 名称（即原变换的 source frame）；"
                            "省略时输出沿用输入 frame_id 标签",
                semantic="输出 Pose.frame_id 标签；不改变逆变换数学结果",
            ),),
            outputs={"pose": "Pose"},
            tags=("geometry", "se3", "pose", "inverse"),
            units={"pose": "m (position); dimensionless (quaternion)"},
            output_semantics={
                "pose": "输入位姿的逆 T_source_target：position=-Rᵀ·t (m)，orientation 为共轭"
                        "单位四元数 (x,y,z,w)；frame_id 为 source_frame 或沿用输入标签",
            },
            frame_requirement=(
                "输入 pose = T_target_source；输出 T_source_target。Pose 只携带 target frame "
                "名称，逆变换的 target（原 source）名称无法自动推断，可用 source_frame 显式指定"
            ),
            scope="SE(3) 刚体位姿求逆；纯数学计算，不访问 ROS TF/坐标树",
            unsupported_conditions=(
                "输入不是 Pose 实例", "position 含 NaN/Inf", "四元数零范数",
            ),
            success_criteria=(
                "输出为有限 Pose 且四元数为单位范数",
                "Pose∘PoseInverse 与恒等位姿误差 <= 1e-9（单元测试覆盖）",
            ),
            math_formula="T⁻¹ = [[Rᵀ, −Rᵀ·t], [0, 1]]; q⁻¹ = q* = (−x,−y,−z,w)",
            algorithm="直接调用 core.types.Pose.inverse()；如提供 source_frame 则替换输出 frame_id",
            exceptions=("VALIDATION_ERROR: 输入不是 Pose",),
            examples=(
                {"inputs": {"pose": {"$type": "Pose", "position": [1.0, 0.0, 0.0],
                                     "orientation": [0.0, 0.0, 0.0, 1.0],
                                     "frame_id": "base"}},
                 "outputs": {"pose": {"$type": "Pose", "position": [-1.0, 0.0, 0.0],
                                      "orientation": [0.0, 0.0, 0.0, 1.0],
                                      "frame_id": "base"}}},
            ),
        )

    def execute(self, inputs, context):
        pose = _as_pose(inputs["pose"], "pose")
        inverse = pose.inverse()
        source_frame = inputs.get("source_frame")
        if source_frame is not None:
            if not isinstance(source_frame, str) or not source_frame.strip():
                raise ValidationError("source_frame 若提供则必须为非空字符串")
            inverse.frame_id = source_frame
        return {"pose": inverse}

    def verify(self, result, context=None):
        return VerificationInfo(passed=True, checks=_pose_checks(result.get("pose")),
                                message="检查输出为有限位姿且四元数为单位范数")


class TransformComposeSkill(BaseSkill):
    """链式组合多个已知 SE(3) 变换。

    数学（``transforms`` 按“先应用第一个”的顺序给出）::

        p_after = T_n · ... · T_2 · T_1 · p_before
        result  = T_n @ ... @ T_2 @ T_1  ∈ SE(3)

    即 ``transforms[0]`` 最先作用于点，``transforms[-1]`` 最后；矩阵乘积顺序与
    点作用顺序相反。等价于把相邻坐标系变换从 source 侧到 target 侧依次列出。
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.transform_compose",
            name="Transform Compose",
            description="链式组合多个 SE(3) 齐次变换：result = T_n @ ... @ T_2 @ T_1",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"transforms": "np.ndarray"},
            outputs={"transform": "np.ndarray"},
            tags=("geometry", "se3", "transform", "compose", "chain"),
            units={"transform": "m (translation); rotation dimensionless"},
            output_semantics={
                "transform": "组合后的 4x4 齐次变换 (T_n @ ... @ T_1)；transform[0] 最先应用",
            },
            frame_requirement=(
                "每个输入都是 T_target_source；transforms 按应用顺序（从 source 侧到 target 侧）"
                "排列。Pose/frame 名称不参与计算：本技能只做纯数学矩阵链乘，不做 TF lookup"
            ),
            scope=(
                "纯数学 SE(3) 链式组合：接受 (4,4) 或 (N,4,4)，1 <= N <= 256；"
                "不实现 ROS TF、动态坐标树或外部状态管理"
            ),
            unsupported_conditions=(
                "transforms 非 (4,4)/(N,4,4)",
                "链长为 0",
                "链长超过 256",
                "任一矩阵非 SE(3)",
                "含 NaN/Inf",
            ),
            success_criteria=(
                "输出为合法 SE(3) 矩阵（最后一行 [0,0,0,1]，旋转块正交且 det=+1）",
                "链式结果与逐次左乘验证一致（误差 <= 1e-9）",
            ),
            math_formula="result = T_n @ ... @ T_2 @ T_1（transforms[0] 最先作用于点）",
            algorithm="校验每个矩阵属于 SE(3)；按顺序 result = T_i @ result 累乘；"
                      "返回 4x4 矩阵",
            exceptions=(
                "VALIDATION_ERROR: 输入形状非法/含非有限值",
                "OUT_OF_RANGE: 链长超过 256",
                "VALIDATION_ERROR: 任一矩阵不属于 SE(3)",
            ),
            examples=(
                {"inputs": {"transforms": [
                    [[1, 0, 0, 0.1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                    [[1, 0, 0, 0], [0, 1, 0, 0.2], [0, 0, 1, 0], [0, 0, 0, 1]]]},
                 "outputs": {"transform": [[1, 0, 0, 0.1], [0, 1, 0, 0.2],
                                           [0, 0, 1, 0], [0, 0, 0, 1]]}},
            ),
        )

    def execute(self, inputs, context):
        chain = _as_transform_chain(inputs["transforms"], "transforms")
        return {"transform": _chain_product(chain)}

    def verify(self, result, context=None):
        return VerificationInfo(
            passed=True, checks=_transform_checks(result.get("transform")),
            message="检查输出为合法 SE(3) 齐次变换")


class TransformInverseSkill(BaseSkill):
    """SE(3) 齐次变换求逆。

    数学::

        T = [[R, t], [0, 1]]  ⇒  T⁻¹ = [[Rᵀ, −Rᵀ·t], [0, 1]]
    """

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.transform_inverse",
            name="Transform Inverse",
            description="求 SE(3) 齐次变换矩阵的逆：T⁻¹ = [[Rᵀ, −Rᵀ·t], [0, 1]]",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"transform": "np.ndarray"},
            outputs={"inverse": "np.ndarray"},
            tags=("geometry", "se3", "transform", "inverse"),
            units={"transform": "m (translation); rotation dimensionless",
                   "inverse": "m (translation); rotation dimensionless"},
            output_semantics={
                "inverse": "输入变换的逆 4x4 矩阵：T⁻¹=[[Rᵀ, −Rᵀ·t], [0,1]]，即 source→target 的反向",
            },
            frame_requirement=(
                "输入 T_target_source；输出 T_source_target。矩阵本身不含 frame 名称，"
                "frame 语义由调用方跟踪"
            ),
            scope="纯数学 SE(3) 矩阵求逆；不实现 ROS TF/坐标树",
            unsupported_conditions=(
                "transform 非 4x4", "最后一行非 [0,0,0,1]",
                "旋转块非正交或 det != +1", "含 NaN/Inf",
            ),
            success_criteria=(
                "输出为合法 SE(3) 矩阵",
                "T·T⁻¹ 与单位矩阵误差 <= 1e-9（单元测试覆盖）",
            ),
            math_formula="T⁻¹ = [[Rᵀ, −Rᵀ·t], [0, 1]]（等价 numpy.linalg.inv 的刚体闭式解）",
            algorithm="校验 SE(3) 后取 Rᵀ 与 −Rᵀ·t，组装 4x4 矩阵（不做一般矩阵求逆，避免数值误差）",
            exceptions=("VALIDATION_ERROR: transform 非 SE(3)",),
            examples=(
                {"inputs": {"transform": [[1, 0, 0, 1.0], [0, 1, 0, 2.0],
                                          [0, 0, 1, 3.0], [0, 0, 0, 1]]},
                 "outputs": {"inverse": [[1, 0, 0, -1.0], [0, 1, 0, -2.0],
                                         [0, 0, 1, -3.0], [0, 0, 0, 1]]}},
            ),
        )

    def execute(self, inputs, context):
        transform = require_homogeneous_transform(inputs["transform"], "transform")
        rotation = transform[:3, :3]
        inverse = np.eye(4)
        inverse[:3, :3] = rotation.T
        inverse[:3, 3] = -rotation.T @ transform[:3, 3]
        return {"inverse": inverse}

    def verify(self, result, context=None):
        return VerificationInfo(
            passed=True, checks=_transform_checks(result.get("inverse")),
            message="检查输出为合法 SE(3) 齐次变换")


class PoseToTransformSkill(BaseSkill):
    """Pose → 4x4 齐次变换矩阵（复用 Pose.to_transform_matrix）。"""

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.pose_to_transform",
            name="Pose To Transform",
            description="把 Pose（position + quaternion (x,y,z,w)）转换为 4x4 SE(3) 齐次变换矩阵",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"pose": "Pose"},
            outputs={"transform": "np.ndarray"},
            tags=("geometry", "se3", "pose", "transform", "conversion"),
            units={"transform": "m (translation); rotation dimensionless"},
            output_semantics={
                "transform": "T = [[R(q), position], [0, 0, 0, 1]]，其中 R(q) 由单位四元数"
                             " (x,y,z,w) 计算；帧语义沿用 pose.frame_id",
            },
            frame_requirement=(
                f"{_SE3_CONVENTIONS}；Pose.frame_id 记录 target frame 名称，转换不改变 frame 语义"
            ),
            scope="单方向转换 Pose→矩阵；不处理非 SE(3) 位姿（Pose 构造已校验）",
            unsupported_conditions=("输入不是 Pose 实例",),
            success_criteria=(
                "输出为合法 SE(3) 矩阵",
                "transform→pose→transform 往返误差 <= 1e-9（单元测试覆盖）",
            ),
            math_formula="T = [[R(q), p], [0,1]]，R(q) 为四元数 (x,y,z,w) 的旋转矩阵",
            algorithm="复用 core.types.Pose.to_transform_matrix()；不重复实现四元数→矩阵",
            exceptions=("VALIDATION_ERROR: 输入不是 Pose",),
            examples=(
                {"inputs": {"pose": {"$type": "Pose", "position": [1.0, 2.0, 3.0],
                                     "orientation": [0.0, 0.0, 0.0, 1.0],
                                     "frame_id": "base"}},
                 "outputs": {"transform": [[1.0, 0.0, 0.0, 1.0],
                                           [0.0, 1.0, 0.0, 2.0],
                                           [0.0, 0.0, 1.0, 3.0],
                                           [0.0, 0.0, 0.0, 1.0]]}},
            ),
        )

    def execute(self, inputs, context):
        pose = _as_pose(inputs["pose"], "pose")
        return {"transform": pose.to_transform_matrix()}

    def verify(self, result, context=None):
        return VerificationInfo(
            passed=True, checks=_transform_checks(result.get("transform")),
            message="检查输出为合法 SE(3) 齐次变换")


class TransformToPoseSkill(BaseSkill):
    """4x4 齐次变换矩阵 → Pose（复用 Pose.from_transform_matrix）。"""

    @classmethod
    def build_metadata(cls) -> SkillMetadata:
        return SkillMetadata(
            skill_id="common.geometry.transform_to_pose",
            name="Transform To Pose",
            description="把 4x4 SE(3) 齐次变换矩阵转换为 Pose（position + 单位四元数）",
            category=SkillCategory.COMMON,
            level=SkillLevel.L1,
            inputs={"transform": "np.ndarray"},
            parameter_specs=(SkillParameter(
                name="frame_id", type_name="str", required=False, default=None,
                allows_none=True,
                description="输出 Pose 的 target frame 名称；None 表示不填标签（空字符串）",
                semantic="输出 frame_id；不改变旋转/平移数值",
            ),),
            outputs={"pose": "Pose"},
            tags=("geometry", "se3", "pose", "transform", "conversion"),
            units={"pose": "m (position); dimensionless (quaternion)"},
            output_semantics={
                "pose": "position = T[:3,3] (m)，orientation = rotmat_to_quat(T[:3,:3]) 的"
                        "单位四元数 (x,y,z,w)，frame_id 由参数提供或为空",
            },
            frame_requirement=(
                f"{_SE3_CONVENTIONS}；矩阵本身不含 frame 名称，输出 Pose.frame_id 由 frame_id 参数提供"
            ),
            scope="单方向转换 矩阵→Pose；只接受严格 SE(3) 矩阵",
            unsupported_conditions=(
                "transform 非 4x4", "最后一行非 [0,0,0,1]",
                "旋转块非正交或 det != +1", "含 NaN/Inf",
            ),
            success_criteria=(
                "输出为有限 Pose 且四元数为单位范数",
                "pose→transform→pose 往返误差 <= 1e-9（单元测试覆盖）",
            ),
            math_formula="position = T[:3,3]; orientation = rotmat_to_quat(T[:3,:3])",
            algorithm="校验 SE(3) 后复用 core.types.Pose.from_transform_matrix()；"
                      "frame_id 参数可选，仅作标签",
            exceptions=("VALIDATION_ERROR: transform 非 SE(3)",),
            examples=(
                {"inputs": {"transform": [[1, 0, 0, 1.0], [0, 1, 0, 2.0],
                                          [0, 0, 1, 3.0], [0, 0, 0, 1]],
                            "frame_id": "base"},
                 "outputs": {"pose": {"$type": "Pose", "position": [1.0, 2.0, 3.0],
                                      "orientation": [0.0, 0.0, 0.0, 1.0],
                                      "frame_id": "base"}}},
            ),
        )

    def execute(self, inputs, context):
        transform = require_homogeneous_transform(inputs["transform"], "transform")
        frame_id = inputs.get("frame_id")
        if frame_id is None:
            frame_id = ""
        elif not isinstance(frame_id, str) or not frame_id.strip():
            raise ValidationError("frame_id 若提供则必须为非空字符串")
        return {"pose": Pose.from_transform_matrix(transform, frame_id=frame_id)}

    def verify(self, result, context=None):
        return VerificationInfo(passed=True, checks=_pose_checks(result.get("pose")),
                                message="检查输出为有限位姿且四元数为单位范数")
