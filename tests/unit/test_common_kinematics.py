"""运动学技能测试：FK 数值、IK-FK 回代、Jacobian 有限差分、限位、可达性、契约。

覆盖正常路径、边界值（零位形、限位边界、超时）与异常路径（维度不符、NaN/Inf、
非零 Z、非恒等姿态、异坐标系、缺模型）。限定型技能（限位/可达性）的否定结果
必须表现为 status=success + outputs 判定为 False，而不是 VERIFICATION_FAILED。
"""
import unittest

import numpy as np

from core import Pose, RobotModel
from runtime import SkillRegistry, SkillExecutor, SkillContext
from common.kinematics import (
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
)


class KinematicsTestBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm(link_lengths=(0.3, 0.25, 0.15))
        self.registry = SkillRegistry()
        for cls in (ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
                    CheckJointLimitsSkill, CheckReachabilitySkill):
            self.registry.register(cls())
        self.ctx = SkillContext(robot_model=self.model)
        self.executor = SkillExecutor(self.registry, self.ctx)

    def run_skill(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id} 失败: {result.error}")
        return result.outputs

    def run_failure(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertFalse(result.success, f"{skill_id} 不应成功")
        return result


class TestForwardKinematics(KinematicsTestBase):
    def test_zero_configuration(self):
        pose = self.run_skill("common.kinematics.forward_kinematics",
                              {"joint_positions": np.zeros(3)})["end_effector_pose"]
        np.testing.assert_allclose(pose.position, [0.7, 0.0, 0.0], atol=1e-9)
        self.assertEqual(pose.frame_id, "base")

    def test_known_configuration(self):
        pose = self.run_skill("common.kinematics.forward_kinematics",
                              {"joint_positions": np.array([np.pi / 2, 0.0, 0.0])})["end_effector_pose"]
        np.testing.assert_allclose(pose.position, [0.0, 0.7, 0.0], atol=1e-9)

    def test_orientation_is_total_angle(self):
        q = np.array([0.2, 0.3, -0.1])
        pose = self.run_skill("common.kinematics.forward_kinematics",
                              {"joint_positions": q})["end_effector_pose"]
        angle = 2.0 * np.arctan2(pose.orientation[2], pose.orientation[3])
        self.assertAlmostEqual(angle, float(np.sum(q)), places=9)

    def test_four_dof(self):
        model = RobotModel.create_planar_arm(link_lengths=(0.3, 0.25, 0.15, 0.1))
        executor = SkillExecutor(self.registry, SkillContext(robot_model=model))
        result = executor.execute("common.kinematics.forward_kinematics",
                                  {"joint_positions": np.zeros(4)})
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.outputs["end_effector_pose"].position,
                                   [0.8, 0.0, 0.0], atol=1e-9)

    def test_explicit_robot_model_input(self):
        """P0-1 回归：显式 robot_model 必须可用（本轮修复）。"""
        out = self.run_skill("common.kinematics.forward_kinematics",
                             {"joint_positions": np.zeros(3), "robot_model": self.model})
        pose = out["end_effector_pose"]
        np.testing.assert_allclose(pose.position, [0.7, 0.0, 0.0], atol=1e-9)

    def test_dof_mismatch_rejected(self):
        self.run_failure("common.kinematics.forward_kinematics",
                         {"joint_positions": np.zeros(2)})
        self.run_failure("common.kinematics.forward_kinematics",
                         {"joint_positions": np.zeros(4)})

    def test_nan_and_inf_rejected(self):
        self.run_failure("common.kinematics.forward_kinematics",
                         {"joint_positions": np.array([np.nan, 0.0, 0.0])})
        self.run_failure("common.kinematics.forward_kinematics",
                         {"joint_positions": np.array([np.inf, 0.0, 0.0])})

    def test_missing_model_without_context(self):
        executor = SkillExecutor(self.registry, SkillContext())
        result = executor.execute("common.kinematics.forward_kinematics",
                                  {"joint_positions": np.zeros(3)})
        self.assertFalse(result.success)


class TestJacobian(KinematicsTestBase):
    def test_shape_and_row3_zero(self):
        jacobian = self.run_skill("common.kinematics.compute_jacobian",
                                  {"joint_positions": np.zeros(3)})["jacobian"]
        self.assertEqual(jacobian.shape, (3, 3))
        np.testing.assert_array_equal(jacobian[2, :], np.zeros(3))

    def test_matches_finite_difference(self):
        q = np.array([0.3, -0.2, 0.5])
        eps = 1e-6
        jacobian = self.run_skill("common.kinematics.compute_jacobian",
                                  {"joint_positions": q})["jacobian"]
        p0 = self.run_skill("common.kinematics.forward_kinematics",
                            {"joint_positions": q})["end_effector_pose"].position
        for i in range(3):
            q2 = q.copy()
            q2[i] += eps
            p1 = self.run_skill("common.kinematics.forward_kinematics",
                                {"joint_positions": q2})["end_effector_pose"].position
            np.testing.assert_allclose(jacobian[:, i], (p1 - p0) / eps, atol=1e-5)

    def test_two_and_four_dof_shapes(self):
        for lengths in ((0.3, 0.25), (0.3, 0.25, 0.15, 0.1)):
            model = RobotModel.create_planar_arm(link_lengths=lengths)
            executor = SkillExecutor(self.registry, SkillContext(robot_model=model))
            result = executor.execute("common.kinematics.compute_jacobian",
                                      {"joint_positions": np.zeros(len(lengths))})
            self.assertTrue(result.success)
            self.assertEqual(result.outputs["jacobian"].shape, (3, len(lengths)))

    def test_explicit_robot_model_input(self):
        out = self.run_skill("common.kinematics.compute_jacobian",
                             {"joint_positions": np.zeros(3), "robot_model": self.model})
        self.assertEqual(out["jacobian"].shape, (3, 3))

    def test_dof_mismatch_and_nan_rejected(self):
        self.run_failure("common.kinematics.compute_jacobian",
                         {"joint_positions": np.zeros(2)})
        self.run_failure("common.kinematics.compute_jacobian",
                         {"joint_positions": np.array([np.nan, 0.0, 0.0])})


class TestInverseKinematics(KinematicsTestBase):
    def test_ik_fk_roundtrip(self):
        target = Pose([0.5, 0.2, 0.0])
        out = self.run_skill("common.kinematics.inverse_kinematics", {"target_pose": target})
        self.assertEqual(out["status"], "ok")
        self.assertTrue(out["converged"])
        self.assertLess(out["error_m"], 1e-3)
        fk = self.run_skill("common.kinematics.forward_kinematics",
                            {"joint_positions": out["joint_positions"]})
        self.assertLess(fk["end_effector_pose"].distance_to(target), 1e-3)

    def test_output_contract_fields(self):
        """P1-6 回归：status/reason/tolerance_m 必须出现在输出中。"""
        out = self.run_skill("common.kinematics.inverse_kinematics",
                             {"target_pose": Pose([0.5, 0.2, 0.0])})
        for key in ("joint_positions", "converged", "error_m", "status", "reason", "tolerance_m"):
            self.assertIn(key, out)
        self.assertEqual(out["reason"], "")
        self.assertEqual(out["tolerance_m"], 1e-3)

    def test_multiple_targets(self):
        for target in ([0.4, 0.0, 0.0], [0.0, 0.5, 0.0], [0.6, 0.35, 0.0]):
            out = self.run_skill("common.kinematics.inverse_kinematics",
                                 {"target_pose": Pose(target)})
            self.assertLess(out["error_m"], 1e-3, f"目标 {target} IK 误差过大")

    def test_unreachable_reports_status_not_exception(self):
        result = self.executor.execute("common.kinematics.inverse_kinematics",
                                       {"target_pose": Pose([5.0, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertEqual(result.outputs["status"], "unreachable")
        self.assertIn("工作空间", result.outputs["reason"])

    def test_rejects_nonzero_z(self):
        self.run_failure("common.kinematics.inverse_kinematics",
                         {"target_pose": Pose([0.4, 0.2, 0.05])})

    def test_rejects_non_identity_orientation(self):
        target = Pose([0.4, 0.2, 0.0], [0.0, 0.0, np.sin(0.2), np.cos(0.2)])
        self.run_failure("common.kinematics.inverse_kinematics", {"target_pose": target})

    def test_rejects_foreign_frame(self):
        self.run_failure("common.kinematics.inverse_kinematics",
                         {"target_pose": Pose([0.4, 0.2, 0.0], frame_id="camera")})

    def test_explicit_robot_model_input(self):
        out = self.run_skill("common.kinematics.inverse_kinematics",
                             {"target_pose": Pose([0.5, 0.2, 0.0]), "robot_model": self.model})
        self.assertEqual(out["status"], "ok")

    def test_position_tolerance_parameter(self):
        """宽松容差下 home 起点即视为收敛，且 tolerance_m 回传实际值。"""
        out = self.run_skill("common.kinematics.inverse_kinematics",
                             {"target_pose": Pose([0.5, 0.2, 0.0]),
                              "position_tolerance": 0.5})
        self.assertEqual(out["tolerance_m"], 0.5)
        self.assertLessEqual(out["error_m"], 0.5)

    def test_max_iterations_zero_is_accepted(self):
        result = self.executor.execute("common.kinematics.inverse_kinematics",
                                       {"target_pose": Pose([0.5, 0.2, 0.0]),
                                        "max_iterations": 0})
        self.assertIn(result.outputs.get("status"), ("ok", "unreachable"))
        self.assertEqual(result.error_type, "")

    def test_tiny_timeout_reports_timeout(self):
        result = self.executor.execute("common.kinematics.inverse_kinematics",
                                       {"target_pose": Pose([0.5, 0.2, 0.0]),
                                        "timeout_s": 1e-12})
        self.assertFalse(result.success)
        self.assertEqual(result.outputs["status"], "timeout")
        self.assertIn("超时", result.outputs["reason"])


class TestCheckJointLimits(KinematicsTestBase):
    def test_within_limits(self):
        out = self.run_skill("common.kinematics.check_joint_limits",
                             {"joint_positions": np.array([0.1, 0.2, 0.3])})
        self.assertTrue(out["within_limits"])
        np.testing.assert_allclose(out["clipped"], [0.1, 0.2, 0.3], atol=1e-12)

    def test_over_limit_is_success_negative_assessment(self):
        """P2-7 回归：超限是合法否定评估，不应变成 VERIFICATION_FAILED。"""
        result = self.executor.execute("common.kinematics.check_joint_limits",
                                       {"joint_positions": np.array([4.0, 0.0, 0.0])})
        self.assertTrue(result.success, result.error)
        self.assertFalse(result.outputs["within_limits"])
        np.testing.assert_allclose(result.outputs["clipped"], [np.pi, 0.0, 0.0])

    def test_exact_boundary_is_within(self):
        out = self.run_skill("common.kinematics.check_joint_limits",
                             {"joint_positions": np.array([np.pi, -np.pi, 0.0])})
        self.assertTrue(out["within_limits"])

    def test_tolerance_is_explicit(self):
        """超限量与 tolerance 的关系：默认容差之外必须判 False。"""
        strict = self.run_skill("common.kinematics.check_joint_limits",
                                {"joint_positions": np.array([np.pi + 1e-6, 0.0, 0.0]),
                                 "tolerance": 0.0})
        self.assertFalse(strict["within_limits"])
        loose = self.run_skill("common.kinematics.check_joint_limits",
                               {"joint_positions": np.array([np.pi + 1e-6, 0.0, 0.0]),
                                "tolerance": 1e-5})
        self.assertTrue(loose["within_limits"])

    def test_shape_mismatch_rejected_not_broadcast(self):
        """P0-2 回归：错误形状必须报错，不能广播成虚假 True。"""
        for shape in ((1,), (2,), (4,)):
            result = self.executor.execute("common.kinematics.check_joint_limits",
                                           {"joint_positions": np.zeros(shape)})
            self.assertFalse(result.success, f"shape={shape} 不应成功")
            self.assertEqual(result.error_type, "ValidationError")

    def test_nan_rejected(self):
        result = self.executor.execute("common.kinematics.check_joint_limits",
                                       {"joint_positions": np.array([np.nan, 0.0, 0.0])})
        self.assertFalse(result.success)

    def test_explicit_robot_model_input(self):
        out = self.run_skill("common.kinematics.check_joint_limits",
                             {"joint_positions": np.zeros(3), "robot_model": self.model})
        self.assertTrue(out["within_limits"])


class TestCheckReachability(KinematicsTestBase):
    def test_reachable(self):
        out = self.run_skill("common.kinematics.check_reachability",
                             {"target_pose": Pose([0.4, 0.1, 0.0])})
        self.assertTrue(out["reachable"])
        self.assertEqual(out["status"], "ok")
        self.assertLess(out["error_m"], 1e-3)

    def test_unreachable_is_success_negative_assessment(self):
        result = self.executor.execute("common.kinematics.check_reachability",
                                       {"target_pose": Pose([5.0, 0.0, 0.0])})
        self.assertTrue(result.success, result.error)
        self.assertFalse(result.outputs["reachable"])
        self.assertEqual(result.outputs["status"], "unreachable")
        self.assertIn("工作空间", result.outputs["reason"])

    def test_output_contract_fields(self):
        out = self.run_skill("common.kinematics.check_reachability",
                             {"target_pose": Pose([0.4, 0.1, 0.0])})
        for key in ("reachable", "joint_positions", "error_m", "status", "reason"):
            self.assertIn(key, out)

    def test_tolerance_parameter(self):
        out = self.run_skill("common.kinematics.check_reachability",
                             {"target_pose": Pose([0.7, 0.0, 0.0]), "tolerance": 0.2})
        self.assertTrue(out["reachable"])

    def test_rejects_nonzero_z(self):
        self.run_failure("common.kinematics.check_reachability",
                         {"target_pose": Pose([0.4, 0.0, 0.1])})

    def test_rejects_foreign_frame(self):
        self.run_failure("common.kinematics.check_reachability",
                         {"target_pose": Pose([0.4, 0.0, 0.0], frame_id="camera")})

    def test_explicit_robot_model_input(self):
        out = self.run_skill("common.kinematics.check_reachability",
                             {"target_pose": Pose([0.4, 0.1, 0.0]), "robot_model": self.model})
        self.assertTrue(out["reachable"])


if __name__ == "__main__":
    unittest.main()
