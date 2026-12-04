"""Common 数学与几何技能测试。"""
import unittest
import numpy as np

from core import BaseSkill, SkillMetadata, SkillCategory, SkillLevel, Pose, ValidationError
from runtime import SkillRegistry, SkillExecutor, SkillContext
from common.mathematics import (
    NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
)
from common.geometry import (
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
)


class CommonTestBase(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        for cls in (NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
                    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
                    DecomposeTransformSkill, CoordinateTransformSkill):
            self.registry.register(cls())
        self.executor = SkillExecutor(self.registry, SkillContext())

    def run_skill(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id} 失败: {result.error}")
        return result.outputs


class TestMathSkills(CommonTestBase):
    def test_normalize_vector(self):
        out = self.run_skill("common.math.normalize_vector", {"vector": np.array([3.0, 4.0, 0.0])})
        np.testing.assert_allclose(out["unit_vector"], [0.6, 0.8, 0.0], atol=1e-9)
        self.assertAlmostEqual(out["norm"], 5.0)

    def test_normalize_zero_vector_fails(self):
        result = self.executor.execute("common.math.normalize_vector", {"vector": np.zeros(3)})
        self.assertFalse(result.success)

    def test_transform_points(self):
        T = np.eye(4)
        T[:3, 3] = [1.0, 2.0, 3.0]
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        out = self.run_skill("common.math.transform_points", {"transform": T, "points": pts})
        np.testing.assert_allclose(out["transformed"][0], [1.0, 2.0, 3.0])

    def test_interpolate(self):
        out = self.run_skill("common.math.interpolate_segment", {
            "start": np.array([0.0, 0.0, 0.0]), "end": np.array([1.0, 2.0, 3.0]), "steps": 5,
        })
        self.assertEqual(out["points"].shape, (5, 3))
        np.testing.assert_allclose(out["points"][0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(out["points"][-1], [1.0, 2.0, 3.0], atol=1e-9)


class TestGeometrySkills(CommonTestBase):
    def test_rotation_roundtrip(self):
        angle = 0.7
        R = np.array([[np.cos(angle), -np.sin(angle), 0],
                      [np.sin(angle),  np.cos(angle), 0],
                      [0, 0, 1.0]])
        q = self.run_skill("common.geometry.rotmat_to_quat", {"matrix": R})["quaternion"]
        R2 = self.run_skill("common.geometry.quat_to_rotmat", {"quaternion": q})["matrix"]
        np.testing.assert_allclose(R2, R, atol=1e-6)

    def test_rotmat_output_orthogonal(self):
        q = np.array([0.0, 0.0, np.sin(0.3), np.cos(0.3)])
        result = self.executor.execute("common.geometry.quat_to_rotmat", {"quaternion": q})
        self.assertTrue(result.success)
        self.assertTrue(result.verification.checks["orthogonal"])

    def test_decompose_transform(self):
        p = Pose([1.0, 2.0, 3.0], [0.0, 0.0, np.sin(0.4), np.cos(0.4)])
        out = self.run_skill("common.geometry.decompose_transform", {"transform": p.to_transform_matrix()})
        np.testing.assert_allclose(out["position"], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(out["quaternion"], p.orientation, atol=1e-6)

    def test_coordinate_transform(self):
        pose = Pose([1.0, 0.0, 0.0])
        out = self.run_skill("common.geometry.coordinate_transform", {
            "point": np.array([0.0, 1.0, 0.0]), "pose": pose,
        })
        np.testing.assert_allclose(out["transformed_point"], [1.0, 1.0, 0.0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
