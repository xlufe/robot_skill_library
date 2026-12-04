"""common.mathematics.skills — 向量/插值/点变换技能（L1）。"""
from __future__ import annotations

import numpy as np

from core import BaseSkill, SkillMetadata, SkillCategory, SkillLevel, VerificationInfo, ValidationError


class NormalizeVectorSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.math.normalize_vector", name="Normalize Vector",
            description="向量归一化", category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"vector": "np.ndarray"}, outputs={"unit_vector": "np.ndarray", "norm": "float"},
            tags=["math", "vector"],
        )

    def execute(self, inputs, context):
        v = np.asarray(inputs["vector"], dtype=float)
        norm = float(np.linalg.norm(v))
        if norm < 1e-12:
            raise ValidationError("零向量无法归一化")
        return {"unit_vector": v / norm, "norm": norm}


class TransformPointsSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.math.transform_points", name="Transform Points",
            description="用 4x4 齐次变换矩阵变换点集",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"transform": "np.ndarray", "points": "np.ndarray"},
            outputs={"transformed": "np.ndarray"}, tags=["math", "geometry"],
        )

    def execute(self, inputs, context):
        T = np.asarray(inputs["transform"], dtype=float)
        pts = np.asarray(inputs["points"], dtype=float)
        if T.shape != (4, 4):
            raise ValidationError("变换矩阵必须为 4x4", shape=T.shape)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValidationError("点集形状必须为 (N,3)", shape=pts.shape)
        homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
        return {"transformed": (homogeneous @ T.T)[:, :3]}


class InterpolateSegmentSkill(BaseSkill):
    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.math.interpolate_segment", name="Interpolate Segment",
            description="线性插值生成路径点", category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"start": "np.ndarray", "end": "np.ndarray", "steps": "int"},
            outputs={"points": "np.ndarray"}, tags=["math", "interpolation"],
        )

    def execute(self, inputs, context):
        start = np.asarray(inputs["start"], dtype=float)
        end = np.asarray(inputs["end"], dtype=float)
        steps = int(inputs["steps"])
        if steps < 2:
            raise ValidationError("插值步数至少为 2", steps=steps)
        if start.shape != end.shape:
            raise ValidationError("起点与终点维度不一致")
        ts = np.linspace(0.0, 1.0, steps)[:, None]
        return {"points": start + ts * (end - start)}

    def verify(self, result, context=None):
        pts = result.get("points")
        ok = pts is not None and len(pts) >= 2
        return VerificationInfo(ok, {"has_points": ok})
