"""core.types — 统一数据类型与坐标单位约定。

约定（COORDINATE_CONVENTIONS）：
- 右手坐标系，世界系 Z 轴向上。
- 长度单位：米（m）。
- 角度单位：弧度（rad）。
- 四元数顺序：(x, y, z, w)。
- 时间戳：Unix epoch 秒（float）；0.0 表示未提供。
- valid 字段标记数据是否经过验证；Mock 数据须在来源字段标明。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Optional

import numpy as np

from .exceptions import ConfigurationError, ValidationError

COORDINATE_CONVENTIONS: dict[str, str] = {
    "handedness": "right",
    "world_up_axis": "z",
    "length_unit": "m",
    "angle_unit": "rad",
    "quaternion_order": "xyzw",
    "timestamp_unit": "unix_seconds",
}


def _as_vec3(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,):
        raise ValidationError(f"{name} 必须是长度为 3 的向量", shape=arr.shape)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} 含 NaN 或 Inf")
    return arr


def _as_quat(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (4,):
        raise ValidationError(f"{name} 必须是长度为 4 的四元数 (x,y,z,w)", shape=arr.shape)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} 含 NaN 或 Inf")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValidationError(f"{name} 零范数四元数非法")
    return arr / norm


def _readonly_array(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """复制为内部只读数组；返回的 view 不能再被重新开启 writeable。

    公开属性必须返回 ``_copy_array`` 的副本；本函数只供模型内部存储使用。
    """
    arr = np.array(value, dtype=float, copy=True)
    if shape is not None and arr.shape != shape:
        raise ValidationError(f"{name} shape 非法", expected=shape, actual=arr.shape)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} 含 NaN 或 Inf")
    arr.flags.writeable = False
    view = arr.view()
    view.flags.writeable = False
    return view


def _copy_array(value: Any) -> np.ndarray:
    """返回防御性只读副本；写入抛 ValueError，重新解冻也只影响副本。"""
    arr = np.array(value, dtype=float, copy=True)
    arr.flags.writeable = False
    return arr


def _se3_array(value: Any, name: str = "transform") -> np.ndarray:
    arr = np.array(value, dtype=float, copy=True)
    if arr.shape != (4, 4):
        raise ValidationError(f"{name} 必须为 4x4", shape=arr.shape)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} 含 NaN 或 Inf")
    if not np.allclose(arr[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-9):
        raise ValidationError(f"{name} 最后一行必须为 [0,0,0,1]")
    rot = arr[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-9):
        raise ValidationError(f"{name} 旋转块不满足正交性")
    if abs(float(np.linalg.det(rot)) - 1.0) > 1e-9:
        raise ValidationError(f"{name} 旋转块行列式不为 1")
    return arr


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """四元数 (x,y,z,w) → 3x3 旋转矩阵。

    数学（scalar-last，与 Eigen ``Quaterniond`` / SciPy ``Rotation`` /
    ROS 2 tf2 的 [x,y,z,w] 约定一致）::

        R(q) = I + 2w·[q_v]× + 2·[q_v]×² ，按分量展开：
        R = [[1-2(y²+z²), 2(xy-zw),   2(xz+yw)],
             [2(xy+zw),   1-2(x²+z²), 2(yz-xw)],
             [2(xz-yw),   2(yz+xw),   1-2(x²+y²)]]

    输入先归一化：非单位四元数按 q/‖q‖ 解释（q 与 -q 表示同一旋转），
    零范数四元数会被拒绝。
    """
    x, y, z, w = _as_quat(q, "quaternion")
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _canonicalize_quat(q: np.ndarray) -> np.ndarray:
    """返回等价四元数的规范符号：w>0；w==0 时取首个非零分量为正。"""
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


def rotmat_to_quat(R: np.ndarray, *, canonical: bool = False) -> np.ndarray:
    """3x3 旋转矩阵 → 单位四元数 (x,y,z,w)，采用数值稳定分支法。

    数学（Shepperd 分支法，与 Drake ``RotationMatrixToQuaternion``、
    Eigen ``Quaterniond(Matrix3d)`` 同构）。设 ``t = tr(R)``，选择使
    分母 ``s`` 最大的分支：::

        t > 0        : s = 2√(t+1),        w = s/4, x = (R21-R12)/s, ...
        R00 最大     : s = 2√(1+R00-R11-R22), x = s/4, w = (R21-R12)/s, ...
        R11 最大     : s = 2√(1+R11-R00-R22), y = s/4, w = (R02-R20)/s, ...
        R22 最大     : s = 2√(1+R22-R00-R11), z = s/4, w = (R10-R01)/s, ...

    因为 s 对应四元数最大分量，180° 等临界旋转不会除以接近 0 的数，返回
    的总是一个单位四元数。

    Parameters
    ----------
    R : (3,3) ndarray
        旋转矩阵，必须满足 RᵀR=I、det(R)=+1（容差 1e-6）。
    canonical : bool, default False
        True 时返回 w>=0 的规范符号（对应 SciPy ``as_quat(canonical=True)``）；
        False 时返回与 R 等价的一个单位四元数，符号不作保证。q 与 -q 表示
        同一旋转。
    """
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValidationError("旋转矩阵必须为 3x3", shape=R.shape)
    if not np.all(np.isfinite(R)):
        raise ValidationError("旋转矩阵含 NaN 或 Inf")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6):
        raise ValidationError("旋转矩阵不满足正交性")
    if abs(np.linalg.det(R) - 1.0) > 1e-6:
        raise ValidationError("旋转矩阵行列式不为 1（非合法旋转）")
    tr = float(np.trace(R))
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    quaternion = _as_quat(np.array([qx, qy, qz, qw]), "result quaternion")
    return _canonicalize_quat(quaternion) if canonical else quaternion


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """四元数共轭 (x,y,z,w) -> (-x,-y,-z,w)。"""
    x, y, z, w = _as_quat(q, "quaternion")
    return np.array([-x, -y, -z, w])


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数乘法 (x,y,z,w)，返回 a * b。"""
    ax, ay, az, aw = _as_quat(a, "a")
    bx, by, bz, bw = _as_quat(b, "b")
    return _as_quat(np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]), "product")


@dataclass
class Pose:
    """刚体位姿：位置（米）+ 四元数方向 (x,y,z,w)。"""
    position: np.ndarray
    orientation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    frame_id: str = "world"
    timestamp: float = 0.0
    valid: bool = True

    def __post_init__(self) -> None:
        self.position = _as_vec3(self.position, "Pose.position")
        self.orientation = _as_quat(self.orientation, "Pose.orientation")

    @classmethod
    def identity(cls, frame_id: str = "world") -> "Pose":
        return cls(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), frame_id)

    @classmethod
    def from_rotation_matrix(cls, R: np.ndarray, position: Any, frame_id: str = "world") -> "Pose":
        return cls(_as_vec3(position, "position"), rotmat_to_quat(R), frame_id)

    def to_transform_matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = quat_to_rotmat(self.orientation)
        T[:3, 3] = self.position
        return T

    @classmethod
    def from_transform_matrix(cls, T: np.ndarray, frame_id: str = "world") -> "Pose":
        T = np.asarray(T, dtype=float)
        if T.shape != (4, 4):
            raise ValidationError("变换矩阵必须为 4x4", shape=T.shape)
        if not np.all(np.isfinite(T)):
            raise ValidationError("变换矩阵含 NaN 或 Inf")
        if not np.allclose(T[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-9):
            raise ValidationError("齐次变换矩阵最后一行必须为 [0,0,0,1]")
        return cls(T[:3, 3], rotmat_to_quat(T[:3, :3]), frame_id)

    def inverse(self) -> "Pose":
        R = quat_to_rotmat(self.orientation)
        return Pose(-R.T @ self.position, rotmat_to_quat(R.T), self.frame_id, self.timestamp, self.valid)

    def apply(self, point: Any) -> np.ndarray:
        """把本变换作用于点（米），返回世界坐标点。"""
        return quat_to_rotmat(self.orientation) @ _as_vec3(point, "point") + self.position

    def distance_to(self, other: "Pose") -> float:
        return float(np.linalg.norm(self.position - other.position))


@dataclass
class JointVector:
    """关节向量：位置或速度，单位 rad（旋转关节）或 m（移动关节）。

    ``timestamp`` 是关节样本的采集/更新时刻（Unix 秒），不是读取请求时刻；
    0.0 表示未提供。重复读取同一缓存必须保持原时间戳，不能重新打时间戳伪造
    新鲜度；执行后验证据此判断读数是否为执行后的新样本。
    """
    values: np.ndarray
    names: tuple[str, ...] = ()
    timestamp: float = 0.0
    valid: bool = True

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim != 1:
            raise ValidationError("JointVector 必须为一维数组", shape=self.values.shape)
        if not np.all(np.isfinite(self.values)):
            raise ValidationError("JointVector 关节数值必须有限（拒绝 NaN/Inf）")
        if not np.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValidationError("JointVector 时间戳必须为非负有限值", timestamp=self.timestamp)
        if self.names and len(self.names) != len(self.values):
            raise ValidationError("关节名称数量与关节值数量不一致")

    def __len__(self) -> int:
        return len(self.values)

    def copy(self) -> "JointVector":
        return JointVector(self.values.copy(), self.names, self.timestamp, self.valid)


@dataclass
class Trajectory:
    """轨迹：关节轨迹或末端位姿轨迹。"""
    points: list[Any]
    kind: str = "joint"  # joint | cartesian
    timestamps: list[float] = field(default_factory=list)
    frame_id: str = "world"
    valid: bool = True

    def __post_init__(self) -> None:
        if self.kind not in ("joint", "cartesian"):
            raise ValidationError("Trajectory.kind 必须为 joint 或 cartesian", kind=self.kind)
        if not self.points:
            raise ValidationError("轨迹点不能为空")
        times = np.asarray(self.timestamps, dtype=float)
        if times.shape != (len(self.points),):
            raise ValidationError("时间戳数量与轨迹点数量不一致")
        if not np.all(np.isfinite(times)):
            raise ValidationError("轨迹时间戳必须有限")
        if np.any(times[1:] <= times[:-1]):
            raise ValidationError("轨迹时间戳必须严格递增")
        self.timestamps = times.tolist()
        expected = JointVector if self.kind == "joint" else Pose
        if not all(isinstance(p, expected) for p in self.points):
            raise ValidationError(f"轨迹点类型必须为 {expected.__name__}", kind=self.kind)
        # 点对象可在构造后修改，在接收轨迹时检查实际数据。
        for point in self.points:
            if not np.isfinite(point.timestamp):
                raise ValidationError("轨迹点时间戳必须有限")
            if self.kind == "joint":
                values = np.asarray(point.values)
                if values.shape != (len(self.points[0]),) or not np.all(np.isfinite(values)):
                    raise ValidationError("关节轨迹点维度必须一致且数值有限")
            else:
                _as_vec3(point.position, "轨迹点位置")
                _as_quat(point.orientation, "轨迹点姿态")

    def __len__(self) -> int:
        return len(self.points)

    def is_valid(self) -> bool:
        return self.valid and all(getattr(p, "valid", True) for p in self.points)


@dataclass
class PlanningConstraints:
    """规划约束：关节限位、速度/加速度、位姿容差、碰撞要求、超时。"""
    joint_lower: Optional[np.ndarray] = None
    joint_upper: Optional[np.ndarray] = None
    max_velocity: Optional[np.ndarray] = None
    max_acceleration: Optional[np.ndarray] = None
    position_tolerance: float = 0.01   # m
    orientation_tolerance: float = 0.05  # rad（旋转角）
    collision_free: bool = False  # 未请求；无碰撞检测器时显式请求 True 将失败
    timeout_s: float = 10.0

    def __post_init__(self) -> None:
        for name in ("joint_lower", "joint_upper", "max_velocity", "max_acceleration"):
            value = getattr(self, name)
            if value is not None:
                arr = np.asarray(value, dtype=float)
                if arr.ndim != 1:
                    raise ValidationError(f"PlanningConstraints.{name} 必须为一维数组")
                if not np.all(np.isfinite(arr)):
                    raise ValidationError(f"PlanningConstraints.{name} 必须全为有限值")
                setattr(self, name, arr)
        if not np.isfinite(self.position_tolerance) or self.position_tolerance <= 0:
            raise ValidationError("位置容差必须为正且有限")
        if not np.isfinite(self.orientation_tolerance) or self.orientation_tolerance <= 0:
            raise ValidationError("姿态容差必须为正且有限")
        if not np.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValidationError("timeout_s 必须为正且有限")
        for name in ("max_velocity", "max_acceleration"):
            value = getattr(self, name)
            if value is not None and np.any(value <= 0):
                raise ValidationError(f"PlanningConstraints.{name} 必须全为正且有限")
        if self.joint_lower is not None and self.joint_upper is not None:
            if self.joint_lower.shape != self.joint_upper.shape:
                raise ValidationError("关节上下限维度不一致")
            if np.any(self.joint_lower > self.joint_upper):
                raise ValidationError("关节下限大于上限")

    @classmethod
    def from_robot_model(cls, model: "RobotModel", **kwargs: Any) -> "PlanningConstraints":
        return cls(**kwargs).for_model(model)

    def effective_velocity_mask(self) -> Optional[np.ndarray]:
        """返回 ``max_velocity`` 的有效关节掩码；None 表示没有速度约束。

        由 :meth:`for_model` 产生的结果会保留逐关节掩码：部分关节没有模型速度
        限制且请求未覆盖时，其速度值为 NaN 且掩码为 False，不得按 0/Inf 使用。
        调用者自行构造的完整 ``max_velocity`` 数组视为全部关节有效。
        """
        if self.max_velocity is None:
            return None
        mask = getattr(self, "_velocity_mask", None)
        if mask is None:
            return np.ones(np.shape(self.max_velocity), dtype=bool)
        return np.asarray(mask, dtype=bool).copy()

    def for_model(self, model: "RobotModel") -> "PlanningConstraints":
        """按当前请求生成独立的有效约束，模型限位与速度限制不能被放宽。"""
        requested_velocity = (None if self.max_velocity is None
                              else np.array(self.max_velocity, dtype=float, copy=True))
        if requested_velocity is not None and requested_velocity.shape != (model.dof,):
            raise ValidationError("max_velocity 长度必须等于模型 dof")
        requested_mask = getattr(self, "_velocity_mask", None)
        # 先复制并校验其余字段；velocity 由模型逐关节合并，避免 NaN 占位值
        # （部分关节未约束）触发构造期校验。
        effective = replace(self, max_velocity=None)
        if (effective.max_acceleration is not None
                and effective.max_acceleration.shape != (model.dof,)):
            raise ValidationError("max_acceleration 长度必须等于模型 dof")
        effective.joint_lower, effective.joint_upper = model.effective_joint_limits(
            effective.joint_lower, effective.joint_upper)
        velocity_limits = getattr(model, "velocity_limits", None)
        if callable(velocity_limits):
            velocity, mask = velocity_limits(requested_velocity, requested_mask)
        else:
            # 兼容仅实现旧接口的模型替身：只有模型级 max_velocity 可用。
            model_speed = getattr(model, "max_velocity", None)
            if model_speed is None:
                velocity = requested_velocity
                mask = (None if velocity is None
                        else np.ones(model.dof, dtype=bool)
                        if requested_mask is None
                        else np.asarray(requested_mask, dtype=bool).copy())
                if velocity is not None and not np.all(
                        np.isfinite(velocity[mask]) & (velocity[mask] > 0)):
                    raise ValidationError("max_velocity 必须为有限正数")
            else:
                model_speed = np.asarray(model_speed, dtype=float)
                if (model_speed.shape != (model.dof,)
                        or not np.all(np.isfinite(model_speed) & (model_speed > 0))):
                    raise ValidationError("模型 max_velocity 必须与 dof 匹配且为有限正数")
                velocity = (model_speed.copy() if requested_velocity is None
                            else np.minimum(model_speed, requested_velocity))
                mask = np.ones(model.dof, dtype=bool)
        if mask is not None and bool(np.any(mask)):
            object.__setattr__(effective, "max_velocity", velocity)
            object.__setattr__(effective, "_velocity_mask", mask)
        else:
            # 模型与请求都没有速度约束：保持 None，不增加任何伪造约束。
            object.__setattr__(effective, "max_velocity", None)
        return effective


class JointType(str, Enum):
    """三维串联链关节类型。"""
    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"


_JOINT_ARRAY_FIELDS = frozenset({"axis", "origin_position", "origin_quaternion"})
_JOINT_PRIVATE = {name: f"_{name}" for name in _JOINT_ARRAY_FIELDS}


@dataclass(frozen=True)
class JointModel:
    """三维串联链的单关节几何与限位描述。

    ``axis`` 在关节零位系中表达；``origin_position/origin_quaternion`` 为父连杆系
    → 关节零位系的固定 SE(3)。数组为内部只读，公开属性返回防御性副本。
    """
    name: str
    joint_type: JointType
    axis: np.ndarray
    origin_position: np.ndarray
    origin_quaternion: np.ndarray
    lower: float
    upper: float
    home: float = 0.0
    max_velocity: float | None = None

    def __getattribute__(self, name: str):
        if name in _JOINT_ARRAY_FIELDS:
            state = object.__getattribute__(self, "__dict__")
            private = _JOINT_PRIVATE[name]
            if private in state:
                return _copy_array(state[private])
        return object.__getattribute__(self, name)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("JointModel.name 必须为非空字符串")
        joint_type = self.joint_type
        if isinstance(joint_type, str):
            joint_type = JointType(joint_type)
        if not isinstance(joint_type, JointType):
            raise ValidationError("JointModel.joint_type 必须为 revolute 或 prismatic")
        object.__setattr__(self, "joint_type", joint_type)

        axis = _readonly_array(self.axis, "JointModel.axis", (3,))
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-12 or abs(norm - 1.0) > 1e-9:
            raise ValidationError(
                "JointModel.axis 必须为单位向量", norm=norm, tolerance=1e-9)
        object.__setattr__(self, "axis", axis)
        object.__setattr__(
            self, "origin_position",
            _readonly_array(self.origin_position, "JointModel.origin_position", (3,)))
        quat = _readonly_array(
            self.origin_quaternion, "JointModel.origin_quaternion", (4,))
        qnorm = float(np.linalg.norm(quat))
        if qnorm <= 1e-12:
            raise ValidationError("JointModel.origin_quaternion 不得为零四元数")
        object.__setattr__(self, "origin_quaternion", _readonly_array(
            quat / qnorm, "JointModel.origin_quaternion", (4,)))

        for field_name in ("lower", "upper", "home"):
            value = getattr(self, field_name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
                raise ValidationError(f"JointModel.{field_name} 必须为有限数值")
        if not (self.lower <= self.home <= self.upper):
            raise ValidationError(
                "JointModel 必须满足 lower <= home <= upper",
                lower=self.lower, home=self.home, upper=self.upper)
        if self.max_velocity is not None:
            if (isinstance(self.max_velocity, (bool, np.bool_))
                    or not np.isfinite(self.max_velocity) or self.max_velocity <= 0):
                raise ValidationError("JointModel.max_velocity 必须为有限正数或 None")
        # 数组转入私有只读存储；公开字段名仅通过只读属性访问副本。
        for public, private in _JOINT_PRIVATE.items():
            object.__setattr__(self, private, object.__getattribute__(self, public))
            object.__delattr__(self, public)


@dataclass(frozen=True, slots=True)
class RobotCapabilities:
    """机器人能力声明：明确区分运动学能力与任务级状态模拟。

    所有字段均为保守声明：未提供即视为不支持，禁止把 XY 平面运动
    伪装成真实三维运动。
    """
    cartesian_translation_axes: tuple[str, ...] = ("x", "y")
    supports_orientation_control: bool = False
    supports_vertical_motion: bool = False
    supports_grasping: bool = True
    supports_collision_checking: bool = False
    supports_timed_trajectory: bool = False
    supports_force_control: bool = False
    execution_mode: str = "kinematics"  # kinematics | task_state_simulation

    def __post_init__(self) -> None:
        axes = tuple(self.cartesian_translation_axes)
        if any(axis not in ("x", "y", "z") for axis in axes):
            raise ValidationError("平移轴只能为 x、y 或 z")
        object.__setattr__(self, "cartesian_translation_axes", axes)
        for flag in (self.supports_orientation_control, self.supports_vertical_motion, self.supports_grasping,
                     self.supports_collision_checking, self.supports_timed_trajectory, self.supports_force_control):
            if not isinstance(flag, (bool, np.bool_)):
                raise ValidationError("能力标志必须为布尔值")

    def requires(self, capability: str) -> bool:
        """检查是否具备指定能力。"""
        mapping = {
            "vertical_motion": self.supports_vertical_motion,
            "orientation_control": self.supports_orientation_control,
            "grasping": self.supports_grasping,
            "collision_checking": self.supports_collision_checking,
            "timed_trajectory": self.supports_timed_trajectory,
            "force_control": self.supports_force_control,
        }
        if capability.startswith("translation_"):
            axis = capability.split("_", 1)[1]
            return axis in self.cartesian_translation_axes
        return mapping.get(capability, False)

    def missing(self, *capabilities: str) -> tuple[str, ...]:
        return tuple(c for c in capabilities if not self.requires(c))


_ROBOT_ARRAY_FIELDS = frozenset({
    "joint_lower", "joint_upper", "link_lengths", "home_configuration",
    "max_velocity", "end_effector_offset",
})
_ROBOT_PRIVATE = {name: f"_{name}" for name in _ROBOT_ARRAY_FIELDS}
_ROBOT_STRUCTURAL_FIELDS = frozenset({
    "dof", "joint_names", "joints", "kinematics_type", "base_frame",
    "end_effector_frame", "link_lengths",
})


@dataclass
class RobotModel:
    """统一机器人模型描述，支持 planar_revolute 与 serial_chain。

    ``planar_revolute`` 继续以 ``link_lengths`` + 既有数组为权威来源；
    ``serial_chain`` 以 ``joints`` 为唯一权威来源，其余关节数组为派生只读视图。
    所有数组字段在公开访问时返回防御性副本，内部存储为只读。
    """
    name: str
    dof: int
    joint_names: tuple[str, ...]
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    link_lengths: np.ndarray
    home_configuration: np.ndarray
    max_velocity: Optional[np.ndarray] = None
    kinematics_type: str = "planar_revolute"
    capabilities: Optional[RobotCapabilities] = None
    valid: bool = True
    joints: tuple[JointModel, ...] = ()
    base_frame: str = "base"
    end_effector_frame: str = "ee"
    end_effector_offset: np.ndarray = field(default_factory=lambda: np.eye(4))

    def __getattribute__(self, name: str):
        if name in _ROBOT_ARRAY_FIELDS:
            state = object.__getattribute__(self, "__dict__")
            private = _ROBOT_PRIVATE[name]
            if private in state:
                internal = state[private]
                return None if internal is None else _copy_array(internal)
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        state = object.__getattribute__(self, "__dict__")
        initialized = bool(state.get("_initialized", False))
        if not initialized:
            if name == "kinematics_type" and value not in ("planar_revolute", "serial_chain"):
                raise ValidationError("不支持的 kinematics_type", value=value)
            if name == "capabilities" and value is not None:
                if not isinstance(value, RobotCapabilities):
                    raise ValidationError("capabilities 必须为 RobotCapabilities")
                current = state.get("kinematics_type", "planar_revolute")
                if current == "planar_revolute" and (
                        value.supports_vertical_motion or value.supports_orientation_control
                        or "z" in value.cartesian_translation_axes
                        or value.execution_mode != "kinematics"):
                    raise ValidationError("planar_revolute 仅支持平面运动学，不支持 Z 轴或末端姿态控制")
            super().__setattr__(name, value)
            return
        if (name in _ROBOT_ARRAY_FIELDS or name in _ROBOT_STRUCTURAL_FIELDS
                or name in _ROBOT_PRIVATE.values()):
            raise ValidationError("RobotModel 的结构与数组字段不可修改", field=name)
        if name == "capabilities":
            if value is None:
                value = RobotCapabilities()
            if not isinstance(value, RobotCapabilities):
                raise ValidationError("capabilities 必须为 RobotCapabilities")
            if self.kinematics_type == "planar_revolute" and (
                    value.supports_vertical_motion or value.supports_orientation_control
                    or "z" in value.cartesian_translation_axes
                    or value.execution_mode != "kinematics"):
                raise ValidationError("planar_revolute 仅支持平面运动学，不支持 Z 轴或末端姿态控制")
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_initialized", False)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("RobotModel.name 必须为非空字符串")
        if isinstance(self.dof, (bool, np.bool_)) or not isinstance(self.dof, (int, np.integer)):
            raise ValidationError("RobotModel.dof 必须为正整数")
        if int(self.dof) <= 0:
            raise ValidationError("RobotModel.dof 必须为正")
        object.__setattr__(self, "dof", int(self.dof))
        kinematics_type = self.kinematics_type
        if kinematics_type not in ("planar_revolute", "serial_chain"):
            raise ValidationError("不支持的 kinematics_type", value=kinematics_type)
        object.__setattr__(self, "kinematics_type", kinematics_type)

        raw_lower = object.__getattribute__(self, "joint_lower")
        raw_upper = object.__getattribute__(self, "joint_upper")
        raw_link = object.__getattribute__(self, "link_lengths")
        raw_home = object.__getattribute__(self, "home_configuration")
        raw_velocity = object.__getattribute__(self, "max_velocity")
        raw_offset = object.__getattribute__(self, "end_effector_offset")
        raw_joints = object.__getattribute__(self, "joints")

        if kinematics_type == "serial_chain":
            if raw_joints is None:
                raw_joints = ()
            joints = tuple(raw_joints)
            if not joints or any(not isinstance(j, JointModel) for j in joints):
                raise ValidationError("serial_chain 的 joints 必须为非空 JointModel 元组")
            if self.dof != len(joints):
                raise ValidationError(
                    "serial_chain 的 dof 必须等于 len(joints)",
                    dof=self.dof, joints=len(joints))
            names = tuple(j.name for j in joints)
            if len(set(names)) != len(names):
                raise ValidationError("serial_chain 关节名称必须唯一")
            if self.joint_names and tuple(self.joint_names) != names:
                raise ValidationError("joint_names 与 joints 不一致", expected=names,
                                      actual=tuple(self.joint_names))
            lower = np.array([j.lower for j in joints], dtype=float)
            upper = np.array([j.upper for j in joints], dtype=float)
            home = np.array([j.home for j in joints], dtype=float)
            for field_name, provided, derived in (
                    ("joint_lower", raw_lower, lower),
                    ("joint_upper", raw_upper, upper),
                    ("home_configuration", raw_home, home)):
                arr = np.asarray(provided, dtype=float) if provided is not None else np.array([])
                if arr.size and (arr.shape != (self.dof,) or not np.allclose(arr, derived, atol=1e-12, rtol=0)):
                    raise ValidationError(f"RobotModel.{field_name} 与 joints 不一致", field=field_name)
            link = np.asarray(raw_link, dtype=float) if raw_link is not None else np.array([])
            if link.size:
                raise ValidationError("serial_chain 不允许非空 link_lengths")
            link = np.array([])
            # JointModel 是 serial_chain 速度限制的权威来源：
            # - 全部关节有值：派生完整模型级数组；
            # - 全部/部分关节缺失：模型级数组为 None，逐关节值仍保留在 JointModel，
            #   由 velocity_limits() 按有效掩码暴露，不伪造 0 或 Inf。
            per_joint_velocity = np.array([
                np.nan if j.max_velocity is None else float(j.max_velocity) for j in joints
            ], dtype=float)
            if raw_velocity is None:
                velocity = (per_joint_velocity.copy()
                            if np.all(np.isfinite(per_joint_velocity)) else None)
            else:
                velocity = np.asarray(raw_velocity, dtype=float)
                if velocity.shape != (self.dof,):
                    raise ValidationError("max_velocity 长度必须等于 dof")
                defined = np.isfinite(per_joint_velocity)
                if not np.all(defined):
                    raise ValidationError(
                        "joints 未定义的关节速度不得由模型级 max_velocity 补写",
                        undefined_joints=[j.name for j, ok in zip(joints, defined) if not ok])
                if not np.allclose(velocity, per_joint_velocity, atol=1e-12, rtol=0):
                    raise ValidationError("RobotModel.max_velocity 与 joints 定义不一致")
            object.__setattr__(self, "joints", joints)
            object.__setattr__(self, "joint_names", names)
        else:
            if raw_joints is not None and len(tuple(raw_joints)):
                raise ValidationError("planar_revolute 不允许非空 joints")
            link = np.asarray(raw_link, dtype=float) if raw_link is not None else np.array([])
            if link.shape != (self.dof,):
                raise ValidationError("RobotModel.link_lengths 长度必须等于 dof", shape=link.shape)
            if np.any(link <= 0):
                raise ValidationError("RobotModel 连杆长度必须为正")
            lower = np.asarray(raw_lower, dtype=float) if raw_lower is not None else np.array([])
            upper = np.asarray(raw_upper, dtype=float) if raw_upper is not None else np.array([])
            home = np.asarray(raw_home, dtype=float) if raw_home is not None else np.array([])
            velocity = None if raw_velocity is None else np.asarray(raw_velocity, dtype=float)
            object.__setattr__(self, "joints", ())

        for field_name, arr in (
                ("joint_lower", lower), ("joint_upper", upper),
                ("home_configuration", home)):
            if arr.shape != (self.dof,):
                raise ValidationError(f"RobotModel.{field_name} 长度必须等于 dof", shape=arr.shape)
            if not np.all(np.isfinite(arr)):
                raise ValidationError(f"RobotModel.{field_name} 含 NaN 或 Inf")
        if np.any(lower > upper):
            raise ValidationError("关节下限大于上限")
        if not np.all((home >= lower - 1e-12) & (home <= upper + 1e-12)):
            raise ValidationError("home_configuration 必须满足关节限位")
        if velocity is not None:
            if velocity.shape != (self.dof,):
                raise ValidationError("max_velocity 长度必须等于 dof")
            if not np.all(np.isfinite(velocity)):
                raise ValidationError("max_velocity 含 NaN 或 Inf")
            if np.any(velocity <= 0):
                raise ValidationError("max_velocity 必须为有限正数")
        if self.joint_names and len(self.joint_names) != self.dof:
            raise ValidationError("关节名称数量必须等于 dof")
        if not isinstance(self.base_frame, str) or not self.base_frame.strip():
            raise ValidationError("base_frame 必须为非空字符串")
        if not isinstance(self.end_effector_frame, str) or not self.end_effector_frame.strip():
            raise ValidationError("end_effector_frame 必须为非空字符串")
        offset = _se3_array(raw_offset, "RobotModel.end_effector_offset")

        object.__setattr__(self, "joint_lower", _readonly_array(lower, "joint_lower", (self.dof,)))
        object.__setattr__(self, "joint_upper", _readonly_array(upper, "joint_upper", (self.dof,)))
        object.__setattr__(self, "home_configuration",
                           _readonly_array(home, "home_configuration", (self.dof,)))
        object.__setattr__(self, "link_lengths",
                           _readonly_array(link, "link_lengths", link.shape))
        object.__setattr__(self, "max_velocity",
                           None if velocity is None else _readonly_array(velocity, "max_velocity", (self.dof,)))
        object.__setattr__(self, "end_effector_offset",
                           _readonly_array(offset, "end_effector_offset", (4, 4)))
        # 数组转入私有只读存储；公开字段名仅通过只读属性访问副本。
        for public, private in _ROBOT_PRIVATE.items():
            object.__setattr__(self, private, object.__getattribute__(self, public))
            object.__delattr__(self, public)
        if self.capabilities is None:
            object.__setattr__(self, "capabilities", RobotCapabilities())
        elif not isinstance(self.capabilities, RobotCapabilities):
            raise ValidationError("capabilities 必须为 RobotCapabilities")
        elif kinematics_type == "planar_revolute" and (
                self.capabilities.supports_vertical_motion or self.capabilities.supports_orientation_control
                or "z" in self.capabilities.cartesian_translation_axes
                or self.capabilities.execution_mode != "kinematics"):
            raise ValidationError("planar_revolute 仅支持平面运动学，不支持 Z 轴或末端姿态控制")
        object.__setattr__(self, "_initialized", True)

    @classmethod
    def create_planar_arm(
        cls,
        name: str = "mock_planar_arm",
        link_lengths: Any = (0.3, 0.25, 0.15),
        joint_lower: Any = None,
        joint_upper: Any = None,
    ) -> "RobotModel":
        lengths = np.asarray(link_lengths, dtype=float)
        dof = len(lengths)
        lower = np.full(dof, -np.pi) if joint_lower is None else np.asarray(joint_lower, dtype=float)
        upper = np.full(dof, np.pi) if joint_upper is None else np.asarray(joint_upper, dtype=float)
        return cls(
            name=name, dof=dof,
            joint_names=tuple(f"joint_{i + 1}" for i in range(dof)),
            joint_lower=lower, joint_upper=upper,
            link_lengths=lengths,
            home_configuration=np.zeros(dof),
            max_velocity=np.full(dof, 1.5),
        )

    @classmethod
    def create_serial_chain(
        cls,
        name: str,
        joints: Any,
        *,
        base_frame: str = "base",
        end_effector_frame: str = "ee",
        end_effector_offset: Any = None,
        capabilities: RobotCapabilities | None = None,
    ) -> "RobotModel":
        """按 joints 构造 serial_chain 模型；派生字段由 joints 计算。"""
        joint_tuple = tuple(joints)
        if not joint_tuple or any(not isinstance(j, JointModel) for j in joint_tuple):
            raise ValidationError("create_serial_chain 需要非空 JointModel 序列")
        dof = len(joint_tuple)
        names = tuple(j.name for j in joint_tuple)
        if len(set(names)) != dof:
            raise ValidationError("serial_chain 关节名称必须唯一")
        lower = np.array([j.lower for j in joint_tuple], dtype=float)
        upper = np.array([j.upper for j in joint_tuple], dtype=float)
        home = np.array([j.home for j in joint_tuple], dtype=float)
        if all(j.max_velocity is not None for j in joint_tuple):
            velocity = np.array([float(j.max_velocity) for j in joint_tuple])
        else:
            velocity = None
        offset = np.eye(4) if end_effector_offset is None else end_effector_offset
        return cls(
            name=name, dof=dof, joint_names=names,
            joint_lower=lower, joint_upper=upper,
            link_lengths=np.array([]), home_configuration=home,
            max_velocity=velocity, kinematics_type="serial_chain",
            capabilities=capabilities, joints=joint_tuple,
            base_frame=base_frame, end_effector_frame=end_effector_frame,
            end_effector_offset=offset,
        )

    def velocity_limits(self, requested=None,
                        requested_mask=None) -> tuple[np.ndarray, np.ndarray]:
        """返回逐关节有效速度限制与有效掩码。

        掩码为 ``False`` 的关节在速度数组中为 NaN，表示**未约束**，调用方必须
        按掩码使用，不得把它当作 0 或 Inf。``serial_chain`` 以
        ``JointModel.max_velocity`` 为权威来源；``planar_revolute`` 使用模型级
        ``max_velocity``。

        合并规则：请求只能收紧模型限制。请求覆盖某关节时取两者较小值；模型
        未定义而请求覆盖时采用请求值；两者都未定义时保持未约束。
        ``requested_mask`` 用于把已合并的有效约束再次传入（幂等）。
        """
        if self.kinematics_type == "serial_chain":
            model_velocity = np.array([
                np.nan if joint.max_velocity is None else float(joint.max_velocity)
                for joint in self.joints
            ], dtype=float)
        elif self.max_velocity is None:
            model_velocity = np.full(self.dof, np.nan)
        else:
            model_velocity = np.array(self.max_velocity, dtype=float, copy=True)
        model_mask = np.isfinite(model_velocity)
        if requested is None:
            return model_velocity, model_mask

        req = np.asarray(requested, dtype=float)
        if req.shape != (self.dof,):
            raise ValidationError("max_velocity 长度必须等于模型 dof")
        if requested_mask is None:
            if not np.all(np.isfinite(req) & (req > 0)):
                raise ValidationError("max_velocity 必须为有限正数")
            valid = np.ones(self.dof, dtype=bool)
        else:
            valid = np.asarray(requested_mask, dtype=bool).copy()
            if valid.shape != (self.dof,):
                raise ValidationError("max_velocity 掩码长度必须等于模型 dof")
            if not np.all(np.isfinite(req[valid]) & (req[valid] > 0)):
                raise ValidationError("max_velocity 必须为有限正数")

        effective = model_velocity.copy()
        known = valid & model_mask
        effective[known] = np.minimum(model_velocity[known], req[known])
        unknown = valid & ~model_mask
        effective[unknown] = req[unknown]
        return effective, model_mask | valid

    def effective_joint_limits(self, lower=None, upper=None) -> tuple[np.ndarray, np.ndarray]:
        """按关节合并请求与硬限位；省略的一侧沿用模型限位。"""
        for bound in (self.joint_lower, self.joint_upper, lower, upper):
            if bound is not None and (np.shape(bound) != (self.dof,) or not np.all(np.isfinite(bound))):
                raise ValidationError("关节限位必须与模型 dof 匹配且为有限值")
        lo = self.joint_lower.copy() if lower is None else np.maximum(self.joint_lower, lower)
        hi = self.joint_upper.copy() if upper is None else np.minimum(self.joint_upper, upper)
        if np.any(lo > hi):
            raise ValidationError("有效关节限位无交集")
        return lo, hi

    def within_limits(self, q: Any) -> bool:
        q = np.asarray(q, dtype=float)
        return q.shape == (self.dof,) and bool(np.all(q >= self.joint_lower - 1e-9) and np.all(q <= self.joint_upper + 1e-9))

    def clip_to_limits(self, q: Any) -> np.ndarray:
        """把关节向量裁剪到模型限位；形状必须为 (dof,)，拒绝广播。"""
        q = np.asarray(q, dtype=float)
        if q.shape != (self.dof,):
            raise ValidationError(
                "关节向量长度必须等于模型 dof", expected=self.dof, actual=q.shape,
            )
        if not np.all(np.isfinite(q)):
            raise ValidationError("关节向量必须为有限值（拒绝 NaN/Inf）")
        return np.clip(q, self.joint_lower, self.joint_upper)
