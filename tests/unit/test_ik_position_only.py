"""第二轮 P0：IK 数学正确性、多自由度、position-only 语义测试。"""
import unittest
import numpy as np

from core import Pose, RobotModel, ConfigurationError, ValidationError
from common.kinematics import (
    inverse_kinematics, forward_kinematics, compute_jacobian, IKResult,
)


class TestIKMultiDOF(unittest.TestCase):
    """2/3/4 自由度 IK 与 FK 回代。"""

    def _check_target(self, dof, target_xy):
        lengths = [0.3, 0.25, 0.15, 0.1][:dof]
        model = RobotModel.create_planar_arm(link_lengths=lengths)
        result = inverse_kinematics(Pose([target_xy[0], target_xy[1], 0.0]), model)
        self.assertIsInstance(result, IKResult)
        self.assertTrue(result.success, f"DOF={dof} 目标={target_xy} 状态={result.status} {result.reason}")
        self.assertEqual(result.joint_positions.shape, (dof,))
        self.assertTrue(model.within_limits(result.joint_positions))
        fk = forward_kinematics(result.joint_positions, model)
        err = float(np.linalg.norm(fk.position[:2] - np.array(target_xy)))
        self.assertLess(err, 1e-3, f"DOF={dof} 回代误差={err}")
        self.assertAlmostEqual(result.error_m, err, delta=1e-6)

    def test_2dof(self):
        self._check_target(2, [0.35, 0.15])

    def test_3dof(self):
        self._check_target(3, [0.5, 0.2])

    def test_4dof(self):
        self._check_target(4, [0.45, 0.25])

    def test_multiple_targets_roundtrip(self):
        targets = [[0.4, 0.0], [0.0, 0.5], [0.5, 0.2], [-0.3, 0.3], [0.6, -0.1]]
        for t in targets:
            with self.subTest(target=t):
                self._check_target(3, t)

    def test_singular_configuration(self):
        """完全伸直位形附近：不应静默失败。"""
        model = RobotModel.create_planar_arm()
        result = inverse_kinematics(Pose([0.35, 0.2, 0.0]), model, seed_q=np.zeros(3))
        self.assertTrue(result.success, f"奇异位形未收敛: {result.status}")
        fk = forward_kinematics(result.joint_positions, model)
        self.assertLess(fk.distance_to(Pose([0.35, 0.2, 0.0])), 1e-3)

    def test_unreachable_target(self):
        model = RobotModel.create_planar_arm()
        result = inverse_kinematics(Pose([10.0, 10.0, 0.0]), model)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "unreachable")
        self.assertIn("工作空间", result.reason)

    def test_joint_limit_constraint(self):
        model = RobotModel.create_planar_arm()
        lo = np.array([-0.5, -0.5, -0.5])
        hi = np.array([0.5, 0.5, 0.5])
        result = inverse_kinematics(
            Pose([0.5, 0.2, 0.0]), model, joint_limits=(lo, hi),
        )
        if result.success:
            self.assertTrue(np.all(result.joint_positions >= lo - 1e-9))
            self.assertTrue(np.all(result.joint_positions <= hi + 1e-9))
        else:
            self.assertEqual(result.status, "unreachable")

    def test_direct_ik_cannot_expand_hard_limits(self):
        model = RobotModel.create_planar_arm(link_lengths=[0.5], joint_lower=[0], joint_upper=[0])
        result = inverse_kinematics(Pose([0, 0.5, 0]), model, joint_limits=([-4], [4]))
        self.assertFalse(result.success)
        np.testing.assert_array_equal(result.joint_positions, [0])

    def test_direct_ik_rejects_invalid_seeds_and_bounds(self):
        model = RobotModel.create_planar_arm()
        for values in ([0], [0, 0, np.nan], [0, np.inf, 0]):
            for options in ({"seed_q": values}, {"joint_limits": (None, values)}):
                with self.subTest(options=options), self.assertRaises(ValidationError):
                    inverse_kinematics(Pose([0.7, 0, 0]), model, **options)

    def test_different_initial_configs(self):
        model = RobotModel.create_planar_arm()
        target = Pose([0.4, 0.15, 0.0])
        for seed in [np.zeros(3), np.array([0.5, -0.3, 0.2]), np.array([-0.4, 0.6, -0.2])]:
            with self.subTest(seed=seed):
                result = inverse_kinematics(target, model, seed_q=seed)
                self.assertTrue(result.success)
                fk = forward_kinematics(result.joint_positions, model)
                self.assertLess(fk.distance_to(target), 1e-3)

    def test_jacobian_numerical_all_dof(self):
        for dof in (2, 3, 4):
            model = RobotModel.create_planar_arm(link_lengths=[0.3, 0.25, 0.15, 0.1][:dof])
            q = np.linspace(0.1, -0.2, dof)
            J = compute_jacobian(q, model)
            self.assertEqual(J.shape, (3, dof))
            p0 = forward_kinematics(q, model).position
            for i in range(dof):
                q2 = q.copy(); q2[i] += 1e-6
                p1 = forward_kinematics(q2, model).position
                np.testing.assert_allclose(J[:, i], (p1 - p0) / 1e-6, atol=1e-5)


class TestPositionOnlySemantics(unittest.TestCase):
    """明确拒绝不支持的 Z / 姿态 / frame，不静默投影。"""

    def setUp(self):
        self.model = RobotModel.create_planar_arm()

    def test_reject_nonzero_z(self):
        with self.assertRaises(ConfigurationError) as ctx:
            inverse_kinematics(Pose([0.4, 0.2, 0.05]), self.model)
        self.assertIn("position-only", str(ctx.exception))

    def test_reject_non_identity_orientation(self):
        target = Pose([0.4, 0.2, 0.0], [0.0, 0.0, np.sin(0.2), np.cos(0.2)])
        with self.assertRaises(ConfigurationError) as ctx:
            inverse_kinematics(target, self.model)
        self.assertIn("姿态", str(ctx.exception))

    def test_reject_foreign_frame(self):
        target = Pose([0.4, 0.2, 0.0], frame_id="camera")
        with self.assertRaises(ConfigurationError):
            inverse_kinematics(target, self.model)

    def test_accept_world_frame(self):
        result = inverse_kinematics(Pose([0.4, 0.2, 0.0], frame_id="world"), self.model)
        self.assertTrue(result.success)

    def test_reject_nan_target(self):
        with self.assertRaises(ValidationError):
            inverse_kinematics(Pose([float("nan"), 0.2, 0.0]), self.model)

    def test_ikresult_status_semantics(self):
        ok = IKResult(np.zeros(3), True, 0.0001, "ok")
        self.assertTrue(ok.success)
        bad = IKResult(np.zeros(3), False, 1.0, "unreachable", "目标超出工作空间")
        self.assertFalse(bad.success)
        self.assertEqual(bad.status, "unreachable")


class TestIKOptionalParameters(unittest.TestCase):
    """core 层 IK 可选参数：damping / timeout / max_iterations / 容差校验。"""

    def setUp(self):
        self.model = RobotModel.create_planar_arm()

    def test_damping_is_not_silently_clamped(self):
        """P1-5 回归：damping 在 [1e-6, 1e-2] 内应产生不同的第一步。"""
        target = Pose([0.5, 0.2, 0.0])
        results = {}
        for damping in (1e-6, 1e-2):
            results[damping] = inverse_kinematics(
                target, self.model, seed_q=np.zeros(3),
                damping=damping, max_iterations=1, position_tolerance=1e-9,
            ).joint_positions
        self.assertFalse(
            np.allclose(results[1e-6], results[1e-2]),
            f"damping 被抹平: {results[1e-6]} vs {results[1e-2]}",
        )

    def test_tiny_timeout_reports_timeout(self):
        result = inverse_kinematics(
            Pose([0.5, 0.2, 0.0]), self.model, timeout_s=1e-12,
        )
        self.assertEqual(result.status, "timeout")
        self.assertFalse(result.success)
        self.assertIn("超时", result.reason)

    def test_timeout_validation(self):
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(timeout_s=bad), self.assertRaises(ValidationError):
                inverse_kinematics(Pose([0.5, 0.2, 0.0]), self.model, timeout_s=bad)

    def test_position_tolerance_validation(self):
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(tolerance=bad), self.assertRaises(ValidationError):
                inverse_kinematics(Pose([0.5, 0.2, 0.0]), self.model, position_tolerance=bad)

    def test_damping_validation(self):
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(damping=bad), self.assertRaises(ValidationError):
                inverse_kinematics(Pose([0.5, 0.2, 0.0]), self.model, damping=bad)

    def test_max_iterations_validation(self):
        for bad in (-1, 1.5, True):
            with self.subTest(max_iterations=bad), self.assertRaises(ValidationError):
                inverse_kinematics(Pose([0.5, 0.2, 0.0]), self.model, max_iterations=bad)
        result = inverse_kinematics(Pose([0.5, 0.2, 0.0]), self.model, max_iterations=0)
        self.assertIn(result.status, ("ok", "unreachable"))

    def test_joint_limits_must_have_two_sides(self):
        with self.assertRaises(ValidationError):
            inverse_kinematics(Pose([0.5, 0.2, 0.0]), self.model, joint_limits=([-1.0],))

    def test_same_input_is_reproducible(self):
        target = Pose([0.5, 0.2, 0.0])
        first = inverse_kinematics(target, self.model)
        second = inverse_kinematics(target, self.model)
        np.testing.assert_array_equal(first.joint_positions, second.joint_positions)
        self.assertEqual(first.status, second.status)


if __name__ == "__main__":
    unittest.main()
