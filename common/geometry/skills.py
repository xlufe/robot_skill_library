"""common.geometry.skills — 旋转/变换技能（L1）。"""
from __future__ import annotations

import numpy as np

from core import (
    BaseSkill, SkillMetadata, SkillCategory, SkillLevel, Pose,
    VerificationInfo, quat_to_rotmat, rotmat_to_quat, ValidationError,
)


class RotationMatrixToQuaternionSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.geometry.rotmat_to_quat", name="Rotation Matrix to Quaternion",
            description="旋转矩阵转四元数 (x,y,z,w)",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"matrix": "np.ndarray"}, outputs={"quaternion": "np.ndarray"},
            tags=["geometry", "rotation"],
        )

    def execute(self, inputs, context):
        return {"quaternion": rotmat_to_quat(inputs["matrix"])}

    def verify(self, result, context=None):
        q = np.asarray(result["quaternion"], dtype=float)
        ok = abs(float(np.linalg.norm(q)) - 1.0) < 1e-6
        return VerificationInfo(ok, {"unit_norm": ok})


class QuaternionToRotationMatrixSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.geometry.quat_to_rotmat", name="Quaternion to Rotation Matrix",
            description="四元数 (x,y,z,w) 转旋转矩阵",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"quaternion": "np.ndarray"}, outputs={"matrix": "np.ndarray"},
            tags=["geometry", "rotation"],
        )

    def execute(self, inputs, context):
        return {"matrix": quat_to_rotmat(inputs["quaternion"])}

    def verify(self, result, context=None):
        R = np.asarray(result["matrix"], dtype=float)
        ok = R.shape == (3, 3) and np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        return VerificationInfo(ok, {"orthogonal": ok})


class DecomposeTransformSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.geometry.decompose_transform", name="Decompose Transform",
            description="分解 4x4 变换为位置与四元数",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"transform": "np.ndarray"},
            outputs={"position": "np.ndarray", "quaternion": "np.ndarray"},
            tags=["geometry", "transform"],
        )

    def execute(self, inputs, context):
        T = np.asarray(inputs["transform"], dtype=float)
        if T.shape != (4, 4):
            raise ValidationError("变换矩阵必须为 4x4")
        return {"position": T[:3, 3].copy(), "quaternion": rotmat_to_quat(T[:3, :3])}


class CoordinateTransformSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.geometry.coordinate_transform", name="Coordinate Transform",
            description="把点从一个坐标系变换到另一个坐标系",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"point": "np.ndarray", "pose": "Pose"},
            outputs={"transformed_point": "np.ndarray"},
            tags=["geometry", "frame"],
        )

    def execute(self, inputs, context):
        pose = inputs["pose"]
        if not isinstance(pose, Pose):
            raise ValidationError("pose 必须为 Pose 实例")
        return {"transformed_point": pose.apply(inputs["point"])}
