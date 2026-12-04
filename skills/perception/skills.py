"""skills.perception.skills — 感知技能（第一阶段使用 Mock 数据，明确标记来源）。"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, ImplementationType,
    Pose, ObjectState, RobotState, WorldState, JointVector, GripperState,
    VerificationInfo, ValidationError,
)


def build_mock_world_state() -> WorldState:
    """构造固定的 Mock 桌面场景：红色方块与绿色方块。数据来源明确标记为 mock。"""
    red = ObjectState(
        object_id="red_cube", pose=Pose(np.array([0.35, 0.15, 0.0])),
        dimensions=np.array([0.04, 0.04, 0.04]), semantic_label="red_cube", source="mock",
    )
    green = ObjectState(
        object_id="green_cube", pose=Pose(np.array([0.45, -0.10, 0.0])),
        dimensions=np.array([0.04, 0.04, 0.04]), semantic_label="green_cube", source="mock",
    )
    robot = RobotState(
        joint_positions=JointVector(np.zeros(3)),
        end_effector_pose=Pose(np.array([0.7, 0.0, 0.0])),
        gripper=GripperState(), source="mock",
    )
    return WorldState(robot, {"red_cube": red, "green_cube": green}, source="mock")


def _snapshot_pose(pose: Pose) -> Pose:
    """生成位姿快照，避免共享可变引用。"""
    return Pose(pose.position.copy(), pose.orientation.copy(),
                pose.frame_id, pose.timestamp, pose.valid)


def _snapshot_robot_state(state) -> "RobotState":
    from core.states import RobotState
    ee = _snapshot_pose(state.end_effector_pose) if state.end_effector_pose else None
    return RobotState(
        JointVector(state.joint_positions.values.copy(), state.joint_positions.names,
                    state.joint_positions.timestamp, state.joint_positions.valid),
        JointVector(state.joint_velocities.values.copy(), state.joint_velocities.names,
                    state.joint_velocities.timestamp, state.joint_velocities.valid)
        if state.joint_velocities else None,
        ee, GripperState(state.gripper.open_amount, state.gripper.is_gripping,
                         state.gripper.object_id, state.gripper.valid),
        state.timestamp, state.source, state.valid,
    )


def _snapshot_object(obj: ObjectState) -> ObjectState:
    """生成物体状态快照。"""
    return ObjectState(
        obj.object_id, _snapshot_pose(obj.pose), obj.dimensions.copy(),
        obj.semantic_label, obj.source, obj.confidence, obj.valid,
    )


class DetectObjectSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.detect_object", name="Detect Object",
            description="检测场景中的物体（第一阶段为 Mock 数据）",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={}, outputs={"objects": "dict", "source": "str"},
            implementation_type=ImplementationType.MOCK,
            tags=["vision", "mock"],
        )

    def execute(self, inputs, context):
        # 无世界状态时不静默构造默认物体：返回空观察（有效结果）
        world = context.world_state if context else None
        if world is None:
            # 无场景时数据来自 Mock 空观察，固定标记 mock（不接受 Context 标签篡改）
            objects, source = {}, "mock"
        else:
            objects = {oid: _snapshot_object(obj) for oid, obj in world.objects.items()}
            source = world.source
        if context is not None:
            context.set("detected_objects", objects)
        return {"objects": objects, "source": source, "count": len(objects)}

    def verify(self, result, context=None):
        # 空场景是有效观察；验证的是结构完整性而非物体数量
        ok = isinstance(result.get("objects"), dict) and isinstance(result.get("count"), int)
        return VerificationInfo(ok, {"has_objects_dict": ok, "source_consistent": True})


class EstimateObjectPoseSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.estimate_object_pose", name="Estimate Object Pose",
            description="估计指定物体的位姿",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={"object_id": "str"}, outputs={"pose": "Pose", "source": "str"},
            scope="读取上下文 detected_objects 中的物体快照，未找到时返回 detected=False",
            implementation_type=ImplementationType.MOCK, tags=["pose", "mock"],
        )

    def execute(self, inputs, context):
        objects = (context.get("detected_objects") or {}) if context else {}
        oid = inputs["object_id"]
        if oid not in objects:
            # 未检测到目标：有效否定判定，区别于执行失败
            if context is not None:
                context.set(f"pose.{oid}", None)
            return {"pose": None, "source": "mock",
                    "detected": False, "object_id": oid}
        obj = objects[oid]
        pose = _snapshot_pose(obj.pose)
        if context is not None:
            context.set(f"pose.{oid}", pose)
        return {"pose": pose, "source": obj.source, "detected": True, "object_id": oid}

    def verify(self, result, context=None):
        ok = result.get("pose") is None or isinstance(result.get("pose"), Pose)
        return VerificationInfo(ok, {"pose_valid_or_absent": ok})


class GetSceneStateSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="perception.get_scene_state", name="Get Scene State",
            description="获取完整世界状态（Mock）",
            category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
            inputs={}, outputs={"world_state": "WorldState", "source": "str"},
            implementation_type=ImplementationType.MOCK, tags=["scene", "mock"],
        )

    def execute(self, inputs, context):
        world = context.world_state if context else None
        if world is None:
            # 无场景：返回空 WorldState 快照，不静默构造默认物体
            empty = WorldState(RobotState(JointVector(np.zeros(0))), {},
                               source="mock")
            return {"world_state": empty, "source": empty.source, "object_count": 0}
        snapshot = WorldState(
            _snapshot_robot_state(world.robot_state),
            {oid: _snapshot_object(obj) for oid, obj in world.objects.items()},
            world.timestamp, world.source, world.valid,
        )
        return {"world_state": snapshot, "source": snapshot.source,
                "object_count": len(snapshot.objects)}

    def verify(self, result, context=None):
        ok = isinstance(result.get("world_state"), WorldState)
        return VerificationInfo(ok, {"world_state_valid": ok})
