"""runtime.adapters.mock.task_state_simulator — 任务级状态模拟器。

与机器人运动学执行严格分离：本模拟器不求解 IK、不执行关节运动，
只按任务语义更新物体状态，用于验证三维任务编排逻辑（如堆叠）。
所有结果 source=mock，execution_mode=task_state_simulation。

不得与真实机器人运动能力混淆：使用本模拟器时必须显式声明。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from core.types import Pose, RobotCapabilities
from core.states import ObjectState
from core.skill_result import SkillResult, ExecutionStatus, Provenance


@dataclass(slots=True)
class TaskStateSimulator:
    """独立的任务级状态模拟器（非机器人运动学执行）。"""
    objects: dict[str, ObjectState] = field(default_factory=dict)
    capabilities: ClassVar[RobotCapabilities] = RobotCapabilities(
        cartesian_translation_axes=("x", "y", "z"),
        supports_vertical_motion=True,
        supports_grasping=True,
        execution_mode="task_state_simulation",
    )
    source: ClassVar[str] = "mock"
    held_object_id: str | None = None

    @property
    def execution_mode(self) -> str:
        return "task_state_simulation"

    def __post_init__(self) -> None:
        self.set_objects(self.objects)

    def set_objects(self, objects: dict[str, ObjectState]) -> None:
        self.objects = {}
        for obj in objects.values():
            self.add_object(obj)

    def add_object(self, obj: ObjectState) -> None:
        if obj.source != self.source:
            obj = deepcopy(obj)
            obj.source = self.source
        self.objects[obj.object_id] = obj

    def get_object_pose(self, oid: str) -> Pose | None:
        obj = self.objects.get(oid)
        return obj.pose if obj else None

    def get_object(self, oid: str) -> ObjectState | None:
        return self.objects.get(oid)

    def _result(self, skill_id: str, outputs: dict[str, Any], error: str = "") -> SkillResult:
        return SkillResult(
            skill_id=skill_id, source=self.source,
            status=ExecutionStatus.FAILED if error else ExecutionStatus.SUCCESS,
            error=error, error_type="ValueError" if error else "",
            outputs={**outputs, "execution_mode": self.execution_mode},
            provenance=Provenance(execution_source=self.source, observation_source=self.source,
                                  execution_mode=self.execution_mode, validation_environment=self.execution_mode),
        )

    def task_move_and_place(self, oid: str, target_pose: Pose) -> SkillResult:
        """任务级移动+放置：按任务语义设置物体中心位姿，不做运动学求解。"""
        if oid not in self.objects:
            return self._result("simulator.place", {}, "物体不存在")
        if self.held_object_id != oid:
            return self._result("simulator.place", {}, "未持有该物体")
        self.objects[oid].pose = Pose(
            np.asarray(target_pose.position, dtype=float).copy(),
            target_pose.orientation, frame_id=target_pose.frame_id,
        )
        self.held_object_id = None
        return self._result("simulator.place", {"object_id": oid, "position": self.objects[oid].pose.position.copy()})

    def task_grasp(self, oid: str) -> SkillResult:
        if oid not in self.objects:
            return self._result("simulator.grasp", {}, "物体不存在")
        if self.held_object_id is not None:
            return self._result("simulator.grasp", {}, "夹爪已持有物体")
        self.held_object_id = oid
        return self._result("simulator.grasp", {"object_id": oid})

    def task_lift(self, oid: str, height_m: float) -> SkillResult:
        if self.held_object_id != oid:
            return self._result("simulator.lift", {}, "未持有该物体")
        obj = self.objects[oid]
        obj.pose = Pose(
            obj.pose.position + np.array([0.0, 0.0, height_m]),
            obj.pose.orientation, frame_id=obj.pose.frame_id,
        )
        return self._result("simulator.lift", {"object_id": oid, "height_m": height_m})
