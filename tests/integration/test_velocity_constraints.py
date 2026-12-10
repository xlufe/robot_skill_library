"""第六阶段：部分关节速度限制参与 PlanTrajectory 与 Codec 往返的集成测试。"""
import unittest

import numpy as np

from core import (
    JointModel, JointType, PlanningConstraints, RobotModel,
)
from robot_skill_mcp.codec import decode, encode
from runtime import SkillContext
from skills.planning.skills import PlanTrajectorySkill


def joint(name, origin, max_velocity=None):
    return JointModel(
        name=name, joint_type=JointType.REVOLUTE,
        axis=np.array([0.0, 0.0, 1.0]),
        origin_position=np.array(origin, dtype=float),
        origin_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
        lower=-np.pi, upper=np.pi, home=0.0, max_velocity=max_velocity,
    )


def build_chain(*velocities):
    joints = [
        joint(f"j{i + 1}", [0.3 * i, 0.0, 0.0], velocity)
        for i, velocity in enumerate(velocities)
    ]
    model = RobotModel.create_serial_chain("planning_velocity_chain", joints)
    return model, SkillContext(robot_model=model, source="mock")


class TestPlanTrajectoryPartialVelocity(unittest.TestCase):
    def setUp(self):
        self.skill = PlanTrajectorySkill()

    def plan(self, ctx, start, goal, **extra):
        inputs = {"start_joints": np.asarray(start, dtype=float),
                  "goal_joints": np.asarray(goal, dtype=float)}
        inputs.update(extra)
        return self.skill.execute(inputs, ctx)

    def test_partial_model_limit_reparameterizes_duration(self):
        model, ctx = build_chain(1.0, None)
        result = self.plan(ctx, [0.0, 0.0], [2.0, 0.5], duration_s=2.0)
        # j1 峰值 1.875*2/T <= 1.0 -> T >= 3.75；j2 无约束不参与。
        self.assertAlmostEqual(result["duration_s"], 3.75, places=9)
        self.assertEqual(result["constraint_report"]["velocity"], "verified")

    def test_unconstrained_joint_is_not_rejected(self):
        _, ctx = build_chain(1.0, None)
        # j2 的峰值 1.875*2.0/2 = 1.875 远超 j1 的 1.0，但 j2 未约束。
        result = self.plan(ctx, [0.0, 0.0], [0.5, 2.0], duration_s=2.0)
        self.assertTrue(np.isfinite(result["duration_s"]))
        self.assertGreater(result["max_joint_velocity"], 1.0)
        self.assertEqual(result["constraint_report"]["velocity"], "verified")

    def test_counterexample_complete_request_cannot_relax_model(self):
        """j1=1.0、j2=None，请求 [2,2]：有效约束必须为 [1,2]。"""
        model, ctx = build_chain(1.0, None)
        effective = PlanningConstraints(max_velocity=[2.0, 2.0]).for_model(model)
        np.testing.assert_allclose(effective.max_velocity, [1.0, 2.0])
        result = self.plan(ctx, [0.0, 0.0], [2.0, 2.0], duration_s=2.0,
                           constraints=PlanningConstraints(max_velocity=[2.0, 2.0]))
        # T >= max(1.875*2/1.0, 1.875*2/2.0)=3.75
        self.assertAlmostEqual(result["duration_s"], 3.75, places=9)
        self.assertEqual(result["constraint_report"]["velocity"], "verified")

    def test_no_request_still_applies_model_limit(self):
        _, ctx = build_chain(1.0, None)
        result = self.plan(ctx, [0.0, 0.0], [2.0, 0.0], duration_s=2.0,
                           constraints=PlanningConstraints())
        self.assertAlmostEqual(result["duration_s"], 3.75, places=9)

    def test_all_joints_unconstrained_reports_not_requested(self):
        _, ctx = build_chain(None, None)
        result = self.plan(ctx, [0.0, 0.0], [2.0, 2.0], duration_s=2.0)
        self.assertEqual(result["constraint_report"]["velocity"], "not_requested")
        self.assertAlmostEqual(result["duration_s"], 2.0, places=9)

    def test_all_joints_unconstrained_can_use_request(self):
        _, ctx = build_chain(None, None)
        constraints = PlanningConstraints(max_velocity=[1.0, 1.0])
        result = self.plan(ctx, [0.0, 0.0], [2.0, 2.0], duration_s=2.0,
                           constraints=constraints)
        self.assertEqual(result["constraint_report"]["velocity"], "verified")
        self.assertAlmostEqual(result["duration_s"], 3.75, places=9)

    def test_full_model_velocity_unchanged(self):
        _, ctx = build_chain(1.0, 1.0)
        result = self.plan(ctx, [0.0, 0.0], [2.0, 2.0], duration_s=2.0)
        self.assertEqual(result["constraint_report"]["velocity"], "verified")
        self.assertAlmostEqual(result["duration_s"], 3.75, places=9)

    def test_report_matches_actual_effective_constraint(self):
        """报告与实际参与的约束一致：无约束 -> not_requested。"""
        _, ctx = build_chain(None, None)
        result = self.plan(ctx, [0.0, 0.0], [0.1, 0.1])
        self.assertEqual(result["constraint_report"]["velocity"], "not_requested")
        _, ctx = build_chain(1.0, None)
        result = self.plan(ctx, [0.0, 0.0], [0.1, 0.1])
        self.assertEqual(result["constraint_report"]["velocity"], "verified")


class TestVelocityCodecRoundtrip(unittest.TestCase):
    def test_full_velocity_roundtrip(self):
        model, _ = build_chain(1.0, 2.0)
        payload = encode(model)
        np.testing.assert_allclose(payload["max_velocity"], [1.0, 2.0])
        decoded = decode(payload, "RobotModel")
        np.testing.assert_allclose(decoded.max_velocity, [1.0, 2.0])
        self.assertEqual([j.max_velocity for j in decoded.joints], [1.0, 2.0])
        self.assertEqual(encode(decoded), payload)

    def test_partial_velocity_roundtrip(self):
        model, _ = build_chain(1.0, None)
        payload = encode(model)
        self.assertIsNone(payload["max_velocity"])
        decoded = decode(payload, "RobotModel")
        self.assertIsNone(decoded.max_velocity)
        self.assertEqual([j.max_velocity for j in decoded.joints], [1.0, None])
        self.assertEqual(encode(decoded), payload)

    def test_all_missing_velocity_roundtrip(self):
        model, _ = build_chain(None, None)
        payload = encode(model)
        self.assertIsNone(payload["max_velocity"])
        decoded = decode(payload, "RobotModel")
        self.assertIsNone(decoded.max_velocity)
        self.assertEqual([j.max_velocity for j in decoded.joints], [None, None])


if __name__ == "__main__":
    unittest.main()
