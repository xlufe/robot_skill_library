"""common.kinematics — 运动学基础函数与技能。"""
from .skills import (
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
)
from .skills_3d import (
    ALL_3D_SKILL_CLASSES, ForwardKinematics3DSkill, InverseKinematics3DSkill,
    ComputeJacobian6DSkill, CheckReachability3DSkill,
)
from .core import (
    IKResult, validate_position_only_target,
    forward_kinematics, compute_jacobian, inverse_kinematics,
    check_joint_limits, check_reachability,
)
from .core_3d import (
    FK3DResult, forward_kinematics_3d, compute_jacobian_6d,
    inverse_kinematics_3d, check_reachability_3d, geometric_bound_m,
)

__all__ = [
    "IKResult", "FK3DResult", "validate_position_only_target",
    "forward_kinematics", "compute_jacobian", "inverse_kinematics",
    "check_joint_limits", "check_reachability",
    "forward_kinematics_3d", "compute_jacobian_6d", "inverse_kinematics_3d",
    "check_reachability_3d", "geometric_bound_m",
    "ForwardKinematicsSkill", "InverseKinematicsSkill", "ComputeJacobianSkill",
    "CheckJointLimitsSkill", "CheckReachabilitySkill",
    "ForwardKinematics3DSkill", "InverseKinematics3DSkill",
    "ComputeJacobian6DSkill", "CheckReachability3DSkill", "ALL_3D_SKILL_CLASSES",
]
