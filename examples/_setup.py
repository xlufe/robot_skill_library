"""examples._setup — 示例共享的注册表构建工具。"""
from __future__ import annotations

from core import RobotModel
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from skills import ALL_SKILL_CLASSES
from skills.perception.skills import build_mock_world_state
from workflows import ALL_WORKFLOW_CLASSES
from common.mathematics import (
    NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
)
from common.geometry import (
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
    PoseComposeSkill, PoseInverseSkill, TransformComposeSkill, TransformInverseSkill,
    PoseToTransformSkill, TransformToPoseSkill,
)
from common.kinematics import (
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill, ALL_3D_SKILL_CLASSES,
)
from common.verification import (
    RotationMatrixValiditySkill, QuaternionValiditySkill,
    TransformInverseConsistencySkill, PoseErrorSkill,
    FKIKResidualSkill, JacobianNumericalVerificationSkill,
)

ALL_CLASSES = ALL_SKILL_CLASSES + ALL_WORKFLOW_CLASSES + ALL_3D_SKILL_CLASSES + [
    NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
    PoseComposeSkill, PoseInverseSkill, TransformComposeSkill, TransformInverseSkill,
    PoseToTransformSkill, TransformToPoseSkill,
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
    RotationMatrixValiditySkill, QuaternionValiditySkill,
    TransformInverseConsistencySkill, PoseErrorSkill,
    FKIKResidualSkill, JacobianNumericalVerificationSkill,
]


def build_system(robot_model=None, adapter=None, world_state=None):
    """构建完整系统：注册表 + 执行器 + 上下文。

    默认使用 Mock 适配器与 Mock 桌面场景；传入 adapter（如 MuJoCoAdapter）时
    自动以适配器来源构建对应上下文，未提供 world_state 则读取适配器当前物体状态。
    """
    if adapter is None:
        model = robot_model or RobotModel.create_planar_arm()
        adapter = MockRobotAdapter(model)
        source = "mock"
        world = build_mock_world_state() if world_state is None else world_state
    else:
        model = robot_model or adapter.robot_model
        source = adapter.source
        if world_state is not None:
            world = world_state
        elif hasattr(adapter, "build_world_state"):
            world = adapter.build_world_state()
        else:
            from core import WorldState
            objects = {oid: adapter.get_object(oid) for oid in adapter.list_objects()}
            world = WorldState(adapter.get_robot_state(), objects, source=source)
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        registry.register(cls())
    context = SkillContext(
        robot_adapter=adapter, robot_model=model,
        world_state=world, source=source,
    )
    executor = SkillExecutor(registry, context)
    return registry, executor, context, adapter
