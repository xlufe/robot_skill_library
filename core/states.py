"""core.states — 机器人 / 物体 / 世界状态。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .types import Pose, JointVector, _as_vec3
from .exceptions import ValidationError


@dataclass
class GripperState:
    """夹爪状态：open_amount 0=闭合，1=完全张开。"""
    open_amount: float = 1.0
    is_gripping: bool = False
    object_id: Optional[str] = None
    valid: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.open_amount <= 1.0:
            raise ValidationError("open_amount 必须在 [0,1]")
        if self.is_gripping and not self.object_id:
            raise ValidationError("抓取状态下必须提供 object_id")


@dataclass
class RobotState:
    """机器人完整状态。"""
    joint_positions: JointVector
    joint_velocities: Optional[JointVector] = None
    end_effector_pose: Optional[Pose] = None
    gripper: GripperState = field(default_factory=GripperState)
    timestamp: float = 0.0
    source: str = "mock"
    valid: bool = True

    def is_valid(self) -> bool:
        return self.valid and self.joint_positions.valid


@dataclass
class ObjectState:
    """物体状态。source 必须标明数据来源（mock / simulation / hardware）。"""
    object_id: str
    pose: Pose
    dimensions: np.ndarray
    semantic_label: str = "object"
    source: str = "mock"
    confidence: float = 1.0
    valid: bool = True

    def __post_init__(self) -> None:
        self.dimensions = _as_vec3(self.dimensions, "ObjectState.dimensions")
        if np.any(self.dimensions <= 0):
            raise ValidationError("物体尺寸必须为正")
        if self.source not in ("mock", "simulation", "hardware"):
            raise ValidationError("source 必须为 mock / simulation / hardware", source=self.source)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValidationError("confidence 必须在 [0,1]")

    @property
    def is_mock(self) -> bool:
        return self.source == "mock"


@dataclass
class WorldState:
    """世界状态：机器人 + 物体集合。"""
    robot_state: RobotState
    objects: dict[str, ObjectState] = field(default_factory=dict)
    timestamp: float = 0.0
    source: str = "mock"
    valid: bool = True

    def __post_init__(self) -> None:
        for oid, obj in self.objects.items():
            if obj.object_id != oid:
                raise ValidationError("物体字典键与 object_id 不一致", key=oid, value=obj.object_id)

    def get_object(self, object_id: str) -> Optional[ObjectState]:
        return self.objects.get(object_id)

    def list_objects(self) -> list[str]:
        return sorted(self.objects.keys())

    @property
    def is_mock(self) -> bool:
        return self.source == "mock" or any(o.is_mock for o in self.objects.values())
