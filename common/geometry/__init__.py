"""common.geometry — 空间几何技能（旋转/变换/SE(3) 组合与转换、包围盒碰撞）。"""
from .collision import (
    OBB, obb_from_object, obb_intersects, sphere_intersects_obb,
    collision_pairs, end_effector_collisions, common_frame,
)
from .skills import (
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
)
from .se3_skills import (
    PoseComposeSkill, PoseInverseSkill, TransformComposeSkill, TransformInverseSkill,
    PoseToTransformSkill, TransformToPoseSkill,
)

__all__ = [
    "OBB", "obb_from_object", "obb_intersects", "sphere_intersects_obb",
    "collision_pairs", "end_effector_collisions", "common_frame",
    "RotationMatrixToQuaternionSkill", "QuaternionToRotationMatrixSkill",
    "DecomposeTransformSkill", "CoordinateTransformSkill",
    "PoseComposeSkill", "PoseInverseSkill", "TransformComposeSkill", "TransformInverseSkill",
    "PoseToTransformSkill", "TransformToPoseSkill",
]
