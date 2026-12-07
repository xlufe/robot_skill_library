"""数值验证技能测试（6 个独立验证技能）。

覆盖 Rotation Matrix Validity / Quaternion Validity / Transform Inverse Consistency /
Pose Error / FK IK Residual / Jacobian Numerical Verification 的正常、边界与异常路径，
并验证 strict 模式返回 NUMERICAL_FAILURE 统一错误码。
"""
from __future__ import annotations

import unittest

import numpy as np

from core import Pose, RobotModel
from common.verification import (
    RotationMatrixValiditySkill, QuaternionValiditySkill, TransformInverseConsistencySkill,
    PoseErrorSkill, FKIKResidualSkill, JacobianNumericalVerificationSkill,
)
from runtime import SkillContext, SkillExecutor, SkillRegistry


def rotz(angle: float) -> np.ndarray:
    return np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])


def pose(position, angle=0.0, frame_id="base") -> Pose:
    return Pose(np.asarray(position, dtype=float),
                np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)]),
                frame_id=frame_id)


class VerificationTestBase(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        for cls in (RotationMatrixValiditySkill, QuaternionValiditySkill,
                    TransformInverseConsistencySkill, PoseErrorSkill,
                    FKIKResidualSkill, JacobianNumericalVerificationSkill):
            self.registry.register(cls())
        self.executor = SkillExecutor(
            self.registry, SkillContext(robot_model=RobotModel.create_planar_arm()))

    def run_skill(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id} 失败: {result.error}")
        return result.outputs

    def run_failure(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertFalse(result.success, f"{skill_id} 应拒绝: {inputs!r}")
        return result


class TestRotationMatrixValidity(VerificationTestBase):
    SKILL = "common.verification.rotation_matrix_validity"

    def test_identity_is_valid(self):
        out = self.run_skill(self.SKILL, {"matrix": np.eye(3)})
        self.assertTrue(out["valid"])
        self.assertTrue(out["orthogonal"])
        self.assertTrue(out["det_positive"])
        self.assertAlmostEqual(out["det"], 1.0, places=12)
        self.assertAlmostEqual(out["orthogonal_error"], 0.0, places=12)

    def test_rotation_is_valid(self):
        out = self.run_skill(self.SKILL, {"matrix": rotz(0.7)})
        self.assertTrue(out["valid"])

    def test_scaled_matrix_invalid(self):
        out = self.run_skill(self.SKILL, {"matrix": np.diag([1.0, 2.0, 1.0])})
        self.assertFalse(out["valid"])
        self.assertFalse(out["orthogonal"])
        self.assertGreater(out["orthogonal_error"], 1e-6)

    def test_reflection_invalid(self):
        out = self.run_skill(self.SKILL, {"matrix": np.diag([1.0, 1.0, -1.0])})
        self.assertFalse(out["valid"])
        self.assertTrue(out["orthogonal"])
        self.assertFalse(out["det_positive"])
        self.assertAlmostEqual(out["det"], -1.0, places=12)

    def test_wrong_shape_is_reported(self):
        out = self.run_skill(self.SKILL, {"matrix": np.eye(2)})
        self.assertFalse(out["shape_ok"])
        self.assertFalse(out["valid"])

    def test_atol_parameter_controls_tolerance(self):
        # 轻微偏离正交：误差约 1e-4
        matrix = rotz(0.7)
        matrix[0, 1] += 1e-4
        loose = self.run_skill(self.SKILL, {"matrix": matrix, "atol": 1e-2})
        strict = self.run_skill(self.SKILL, {"matrix": matrix, "atol": 1e-8})
        self.assertTrue(loose["valid"])
        self.assertFalse(strict["valid"])


class TestQuaternionValidity(VerificationTestBase):
    SKILL = "common.verification.quaternion_validity"

    def test_unit_quaternion_valid(self):
        out = self.run_skill(self.SKILL, {"quaternion": np.array([0.0, 0.0, 0.0, 1.0])})
        self.assertTrue(out["valid"])
        np.testing.assert_allclose(out["normalized"], [0.0, 0.0, 0.0, 1.0], atol=1e-15)

    def test_non_unit_quaternion_invalid_but_normalizable(self):
        out = self.run_skill(self.SKILL, {"quaternion": np.array([0.0, 0.0, 0.0, 2.0])})
        self.assertFalse(out["valid"])
        self.assertFalse(out["unit_norm"])
        self.assertAlmostEqual(out["norm"], 2.0, places=12)
        np.testing.assert_allclose(out["normalized"], [0.0, 0.0, 0.0, 1.0], atol=1e-15)

    def test_zero_quaternion_invalid(self):
        out = self.run_skill(self.SKILL, {"quaternion": np.zeros(4)})
        self.assertFalse(out["valid"])
        self.assertFalse(out["nonzero"])
        np.testing.assert_allclose(out["normalized"], np.zeros(4))

    def test_wrong_shape_reported(self):
        out = self.run_skill(self.SKILL, {"quaternion": np.array([1.0, 0.0])})
        self.assertFalse(out["shape_ok"])


class TestTransformInverseConsistency(VerificationTestBase):
    SKILL = "common.verification.transform_inverse_consistency"

    def _transform(self, rotation, translation):
        T = np.eye(4)
        T[:3, :3] = rotation
        T[:3, 3] = translation
        return T

    def test_identity_is_consistent(self):
        out = self.run_skill(self.SKILL, {"transform": np.eye(4)})
        self.assertTrue(out["consistent"])
        np.testing.assert_allclose(out["inverse"], np.eye(4), atol=1e-15)

    def test_known_transform(self):
        T = self._transform(rotz(0.5), [1.0, 2.0, 3.0])
        out = self.run_skill(self.SKILL, {"transform": T})
        self.assertTrue(out["consistent"])
        np.testing.assert_allclose(out["inverse"] @ T, np.eye(4), atol=1e-12)
        self.assertLess(out["max_abs_error"], 1e-12)

    def test_strict_mode_reports_numerical_failure(self):
        # 大平移 + 任意旋转：闭式逆的闭环残差相对 atol=1e-15 过大（浮点极限）
        T = self._transform(rotz(0.4), [1e12, -2e12, 3e12])
        result = self.run_failure(self.SKILL, {"transform": T, "atol": 1e-15, "strict": True})
        self.assertEqual(result.error_code, "NUMERICAL_FAILURE")
        self.assertEqual(result.error_type, "NumericalFailureError")
        self.assertTrue(result.recoverable)

    def test_default_mode_returns_negative_assessment(self):
        T = self._transform(rotz(0.4), [1e12, -2e12, 3e12])
        out = self.run_skill(self.SKILL, {"transform": T, "atol": 1e-15})
        self.assertFalse(out["consistent"])

    def test_non_se3_rejected(self):
        result = self.run_failure(self.SKILL, {"transform": np.diag([1.0, 2.0, 1.0, 1.0])})
        self.assertIn("ValidationError", result.error_type)


class TestPoseError(VerificationTestBase):
    SKILL = "common.verification.pose_error"

    def test_identical_poses_have_zero_error(self):
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([1.0, 2.0, 3.0], angle=0.5),
            "pose_b": pose([1.0, 2.0, 3.0], angle=0.5),
        })
        self.assertTrue(out["within_tolerance"])
        self.assertAlmostEqual(out["position_error"], 0.0, places=12)
        self.assertAlmostEqual(out["orientation_error_rad"], 0.0, places=12)

    def test_translation_error(self):
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([0.0, 0.0, 0.0]),
            "pose_b": pose([0.1, 0.0, 0.0]),
        })
        self.assertAlmostEqual(out["position_error"], 0.1, places=12)
        self.assertFalse(out["within_tolerance"])
        self.assertFalse(out["position_ok"])

    def test_rotation_error(self):
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([0.0, 0.0, 0.0], angle=0.0),
            "pose_b": pose([0.0, 0.0, 0.0], angle=np.pi / 2.0),
        })
        self.assertAlmostEqual(out["orientation_error_rad"], np.pi / 2.0, places=12)
        self.assertTrue(out["position_ok"])
        self.assertFalse(out["orientation_ok"])

    def test_tolerance_parameters(self):
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([0.0, 0.0, 0.0]),
            "pose_b": pose([0.01, 0.0, 0.0]),
            "position_tolerance": 0.02,
        })
        self.assertTrue(out["within_tolerance"])

    def test_frame_mismatch_rejected(self):
        result = self.run_failure(self.SKILL, {
            "pose_a": pose([0.0, 0.0, 0.0], frame_id="base"),
            "pose_b": pose([0.0, 0.0, 0.0], frame_id="camera"),
        })
        self.assertIn("ValidationError", result.error_type)

    def test_relative_pose_available(self):
        out = self.run_skill(self.SKILL, {
            "pose_a": pose([1.0, 0.0, 0.0]),
            "pose_b": pose([2.0, 0.0, 0.0]),
        })
        self.assertIsInstance(out["relative_pose"], Pose)
        np.testing.assert_allclose(out["relative_pose"].position, [1.0, 0.0, 0.0],
                                   atol=1e-12)


class TestFKIKResidual(VerificationTestBase):
    SKILL = "common.verification.fk_ik_residual"

    def test_fk_target_has_zero_residual(self):
        out = self.run_skill(self.SKILL, {
            "joint_positions": np.zeros(3), "target_pose": pose([0.7, 0.0, 0.0]),
        })
        self.assertTrue(out["within_tolerance"])
        self.assertAlmostEqual(out["position_residual_m"], 0.0, places=12)
        self.assertAlmostEqual(out["orientation_residual_rad"], 0.0, places=12)
        self.assertEqual(out["fk_pose"].frame_id, "base")

    def test_target_offset_has_residual(self):
        out = self.run_skill(self.SKILL, {
            "joint_positions": np.zeros(3), "target_pose": pose([0.8, 0.0, 0.0]),
        })
        self.assertAlmostEqual(out["position_residual_m"], 0.1, places=12)
        self.assertFalse(out["position_ok"])
        self.assertFalse(out["within_tolerance"])

    def test_frame_mismatch_rejected(self):
        result = self.run_failure(self.SKILL, {
            "joint_positions": np.zeros(3),
            "target_pose": pose([0.7, 0.0, 0.0], frame_id="camera"),
        })
        self.assertIn("ValidationError", result.error_type)


class TestJacobianNumericalVerification(VerificationTestBase):
    SKILL = "common.verification.jacobian_numerical_verification"

    def test_analytic_matches_central_difference(self):
        out = self.run_skill(self.SKILL, {"joint_positions": np.array([0.1, 0.2, 0.3])})
        self.assertTrue(out["matches"])
        self.assertEqual(out["analytic_jacobian"].shape, (3, 3))
        self.assertEqual(out["numerical_jacobian"].shape, (3, 3))
        self.assertLess(out["max_abs_error"], 1e-9)

    def test_large_epsilon_reports_mismatch(self):
        out = self.run_skill(self.SKILL, {
            "joint_positions": np.array([0.1, 0.2, 0.3]),
            "epsilon": 1e-2, "atol": 1e-9,
        })
        self.assertFalse(out["matches"])
        self.assertGreater(out["max_abs_error"], 1e-9)

    def test_explicit_robot_model(self):
        out = self.run_skill(self.SKILL, {
            "joint_positions": np.zeros(3),
            "robot_model": RobotModel.create_planar_arm(link_lengths=(0.2, 0.2, 0.2)),
        })
        self.assertTrue(out["matches"])


if __name__ == "__main__":
    unittest.main()
