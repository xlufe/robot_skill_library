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
from typing import Any, Optional

import numpy as np

from .exceptions import ValidationError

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


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """四元数 (x,y,z,w) → 3x3 旋转矩阵。"""
    x, y, z, w = _as_quat(q, "quaternion")
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵 → 四元数 (x,y,z,w)，采用数值稳定分支法。"""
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
    return _as_quat(np.array([qx, qy, qz, qw]), "result quaternion")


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
    """关节向量：位置或速度，单位 rad（旋转关节）或 m（移动关节）。"""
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

    def for_model(self, model: "RobotModel") -> "PlanningConstraints":
        """按当前请求生成独立的有效约束，模型限位不能被放宽。"""
        effective = replace(self)  # 调用者可能在构造后修改了约束，重新校验。
        for name in ("max_velocity", "max_acceleration"):
            value = getattr(effective, name)
            if value is not None and value.shape != (model.dof,):
                raise ValidationError(f"{name} 长度必须等于模型 dof")
        effective.joint_lower, effective.joint_upper = model.effective_joint_limits(
            effective.joint_lower, effective.joint_upper)
        if model.max_velocity is not None:
            speed = model.max_velocity
            if speed.shape != (model.dof,) or not np.all(np.isfinite(speed) & (speed > 0)):
                raise ValidationError("模型 max_velocity 必须与 dof 匹配且为有限正数")
            effective.max_velocity = (speed.copy() if effective.max_velocity is None
                                      else np.minimum(speed, effective.max_velocity))
        return effective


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


@dataclass
class RobotModel:
    """统一机器人模型描述。

    kinematics_type 当前支持 planar_revolute（串联旋转关节，连杆沿局部 X 轴），
    用于通用 FK/IK/Jacobian 计算；不假设具体厂商结构。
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

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "kinematics_type" and value != "planar_revolute":
            raise ValidationError("不支持的 kinematics_type", value=value)
        if name == "capabilities":
            if value is None:
                value = RobotCapabilities()
            if not isinstance(value, RobotCapabilities):
                raise ValidationError("capabilities 必须为 RobotCapabilities")
            if (value.supports_vertical_motion or value.supports_orientation_control
                    or "z" in value.cartesian_translation_axes or value.execution_mode != "kinematics"):
                raise ValidationError("planar_revolute 仅支持平面运动学，不支持 Z 轴或末端姿态控制")
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        if self.dof <= 0:
            raise ValidationError("RobotModel.dof 必须为正")
        self.joint_lower = np.asarray(self.joint_lower, dtype=float)
        self.joint_upper = np.asarray(self.joint_upper, dtype=float)
        self.link_lengths = np.asarray(self.link_lengths, dtype=float)
        self.home_configuration = np.asarray(self.home_configuration, dtype=float)
        for field_name, arr in (
            ("joint_lower", self.joint_lower), ("joint_upper", self.joint_upper),
            ("link_lengths", self.link_lengths), ("home_configuration", self.home_configuration),
        ):
            if arr.shape != (self.dof,):
                raise ValidationError(f"RobotModel.{field_name} 长度必须等于 dof", shape=arr.shape)
        for field_name, arr in (("joint_lower", self.joint_lower), ("joint_upper", self.joint_upper),
                                ("link_lengths", self.link_lengths), ("home_configuration", self.home_configuration)):
            if not np.all(np.isfinite(arr)):
                raise ValidationError(f"RobotModel.{field_name} 含 NaN 或 Inf")
        if np.any(self.link_lengths <= 0):
            raise ValidationError("RobotModel 连杆长度必须为正")
        if np.any(self.joint_lower > self.joint_upper):
            raise ValidationError("关节下限大于上限")
        if not self.within_limits(self.home_configuration):
            raise ValidationError("home_configuration 必须满足关节限位")
        if self.max_velocity is not None:
            self.max_velocity = np.asarray(self.max_velocity, dtype=float)
            if self.max_velocity.shape != (self.dof,):
                raise ValidationError("max_velocity 长度必须等于 dof")
        if self.joint_names and len(self.joint_names) != self.dof:
            raise ValidationError("关节名称数量必须等于 dof")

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
        q = np.asarray(q, dtype=float)
        return np.clip(q, self.joint_lower, self.joint_upper)
