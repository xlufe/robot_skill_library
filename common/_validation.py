"""common._validation — Common 算法共享的数值契约校验（不是已注册技能）。

12 个 Common 技能共享同一套输入契约，避免每个 skills.py 重复实现：
- 数组必须是有限实数（拒绝 NaN/Inf，除非显式允许空数组）；
- 形状必须与算法声明一致；
- 旋转矩阵必须属于 SO(3)（正交且 det=+1）；
- 齐次变换矩阵必须属于 SE(3)（最后一行 [0,0,0,1] 且旋转块属于 SO(3)）；
- 四元数必须为 (x,y,z,w) 的非零有限四元数（本函数返回单位化结果）。

参考约定：
- ROS 2 geometry2/tf2：四元数 [x, y, z, w]，变换是 parent ← child，
  ``p_parent = R * p_child + t``；
- Eigen：``Quaterniond.coeffs()`` 为 scalar-last [x, y, z, w]；
- SciPy ``Rotation.as_quat()`` 默认 scalar-last，``canonical=True`` 时 w>=0；
- Drake ``RotationMatrixToQuaternion`` 采用 trace/对角元最大分支保证数值稳定。

所有函数失败时抛 core.exceptions.ValidationError；BaseSkill.run 会把它归一为
SkillResult.failure，因此不在这里做结果包装。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from core.exceptions import ValidationError

ROTATION_ATOL = 1e-6
ZERO_NORM_EPS = 1e-12
HOMOGENEOUS_LAST_ROW = np.array([0.0, 0.0, 0.0, 1.0])
IDENTITY_3 = np.eye(3)


def as_finite_array(
    value: Any,
    name: str,
    *,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
    allow_empty: bool = False,
) -> np.ndarray:
    """把输入转换为 float ndarray，并按需校验维度、形状与有限性。"""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须为数值数组", name=name, actual=type(value).__name__) from exc
    if ndim is not None and array.ndim != ndim:
        raise ValidationError(
            f"{name} 必须为 {ndim} 维数组", name=name, ndim=array.ndim, shape=array.shape,
        )
    if shape is not None and array.shape != shape:
        raise ValidationError(f"{name} 形状必须为 {shape}", name=name, shape=array.shape)
    if array.size == 0 and not allow_empty:
        raise ValidationError(f"{name} 不能为空数组", name=name, shape=array.shape)
    if array.size and not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} 必须全部为有限值（拒绝 NaN/Inf）", name=name)
    return array


def as_vector(value: Any, name: str = "vector", *, length: int | None = None) -> np.ndarray:
    """校验一维向量；length 给定时同时校验分量个数。"""
    array = as_finite_array(value, name, ndim=1)
    if length is not None and array.shape != (length,):
        raise ValidationError(f"{name} 长度必须为 {length}", name=name, shape=array.shape)
    return array


def as_point_cloud(value: Any, name: str = "points") -> np.ndarray:
    """校验点集形状 (N,3)，N >= 1。"""
    array = as_finite_array(value, name, ndim=2, shape=None)
    if array.shape[1] != 3:
        raise ValidationError(f"{name} 形状必须为 (N,3)", name=name, shape=array.shape)
    return array


def require_rotation_matrix(
    matrix: Any,
    name: str = "matrix",
    *,
    atol: float = ROTATION_ATOL,
) -> np.ndarray:
    """校验 3x3 旋转矩阵属于 SO(3)：正交且 det=+1。"""
    rotation = as_finite_array(matrix, name, ndim=2, shape=(3, 3))
    if not np.allclose(rotation.T @ rotation, IDENTITY_3, atol=atol):
        raise ValidationError(
            f"{name} 不满足正交性 R^T R = I（不是旋转矩阵）", name=name, atol=atol,
        )
    determinant = float(np.linalg.det(rotation))
    if abs(determinant - 1.0) > atol:
        raise ValidationError(
            f"{name} 行列式为 {determinant:.6f}，不是合法旋转（det 必须为 +1）",
            name=name, det=determinant,
        )
    return rotation


def require_homogeneous_transform(
    matrix: Any,
    name: str = "transform",
    *,
    atol: float = ROTATION_ATOL,
) -> np.ndarray:
    """校验 4x4 齐次变换矩阵属于 SE(3)。

    最后一行必须为 [0,0,0,1]；左上 3x3 必须是合法旋转矩阵。
    该检查保证 ``p_target = R p_source + t`` 的齐次乘法不会丢失 w 分量。
    """
    transform = as_finite_array(matrix, name, ndim=2, shape=(4, 4))
    if not np.allclose(transform[3, :], HOMOGENEOUS_LAST_ROW, atol=atol):
        raise ValidationError(
            f"{name} 最后一行必须为 [0,0,0,1]（非仿射/投影矩阵会被拒绝）",
            name=name, last_row=transform[3, :].tolist(),
        )
    require_rotation_matrix(transform[:3, :3], f"{name} 旋转块", atol=atol)
    return transform


def require_unit_quaternion(quaternion: Any, name: str = "quaternion") -> np.ndarray:
    """校验四元数 (x,y,z,w) 有限且非零，返回归一化后的单位四元数。"""
    array = as_finite_array(quaternion, name, ndim=1, shape=(4,))
    norm = float(np.linalg.norm(array))
    if norm <= ZERO_NORM_EPS:
        raise ValidationError(f"{name} 为零范数四元数，无法表示旋转", name=name, norm=norm)
    return array / norm


def canonical_quaternion(quaternion: np.ndarray) -> np.ndarray:
    """返回等价单位四元数的规范符号（w>=0；w==0 时取首个非零分量为正）。

    对应 SciPy ``Rotation.as_quat(canonical=True)`` 的符号约定，仅用于需要
    唯一表示的场景；旋转本身与符号无关。
    """
    q = np.asarray(quaternion, dtype=float)
    if q[3] > 0:
        return q
    if q[3] < 0:
        return -q
    for component in q[:3]:
        if component > 0:
            return q
        if component < 0:
            return -q
    return q


def quaternion_norm(quaternion: np.ndarray) -> float:
    """单位四元数偏差：返回 |‖q‖-1|，用于验证公式。"""
    return abs(float(np.linalg.norm(np.asarray(quaternion, dtype=float))) - 1.0)
