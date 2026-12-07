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


def build_system(robot_model=None):
    """构建完整系统：注册表 + 执行器 + Mock 上下文。"""
    model = robot_model or RobotModel.create_planar_arm()
    adapter = MockRobotAdapter(model)
    registry = SkillRegistry()
    for cls in ALL_CLASSES:
        registry.register(cls())
    context = SkillContext(
        robot_adapter=adapter, robot_model=model,
        world_state=build_mock_world_state(), source="mock",
    )
    executor = SkillExecutor(registry, context)
    return registry, executor, context, adapter
