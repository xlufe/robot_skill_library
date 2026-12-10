"""第六阶段：RobotModel 关节速度限制与 PlanningConstraints 合并单元测试。

覆盖：
1. serial_chain 全部/部分/全体未定义 max_velocity 的派生规则；
2. 模型级速度与 JointModel 冲突拒绝（含部分关节补写）；
3. 零/负数/NaN/Inf 速度限制拒绝；
4. PlanningConstraints 部分速度限制的合并与有效掩码；
5. planar_revolute 既有速度约束行为；
6. dataclasses.replace() 兼容性。
"""
import unittest
from dataclasses import replace

import numpy as np

from core import (
    JointModel, JointType, PlanningConstraints, RobotModel, ValidationError,
)


def joint(name, origin, max_velocity=None, lower=-np.pi, upper=np.pi):
    return JointModel(
        name=name, joint_type=JointType.REVOLUTE,
        axis=np.array([0.0, 0.0, 1.0]),
        origin_position=np.array(origin, dtype=float),
        origin_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
        lower=lower, upper=upper, home=0.0, max_velocity=max_velocity,
    )


def chain(*velocities):
    joints = [
        joint(f"j{i + 1}", [0.3 * i, 0.0, 0.0], velocity)
        for i, velocity in enumerate(velocities)
    ]
    return RobotModel.create_serial_chain("velocity_chain", joints)


class TestSerialChainVelocityDerivation(unittest.TestCase):
    def test_all_joints_velocity_derived(self):
        model = chain(1.0, 2.0)
        np.testing.assert_allclose(model.max_velocity, [1.0, 2.0])
        np.testing.assert_allclose(
            [j.max_velocity for j in model.joints], [1.0, 2.0])

    def test_all_joints_missing_velocity_stays_none(self):
        model = chain(None, None)
        self.assertIsNone(model.max_velocity)
        self.assertEqual([j.max_velocity for j in model.joints], [None, None])
        velocity, mask = model.velocity_limits()
        self.assertTrue(np.all(np.isnan(velocity)))
        self.assertFalse(np.any(mask))

    def test_partial_velocity_preserved_per_joint(self):
        model = chain(1.0, None)
        self.assertIsNone(model.max_velocity)
        self.assertEqual(model.joints[0].max_velocity, 1.0)
        self.assertIsNone(model.joints[1].max_velocity)
        velocity, mask = model.velocity_limits()
        self.assertEqual(velocity[0], 1.0)
        self.assertTrue(np.isnan(velocity[1]))
        np.testing.assert_array_equal(mask, [True, False])

    def test_replace_preserves_partial_velocity(self):
        model = chain(1.0, None)
        copied = replace(model, capabilities=model.capabilities)
        np.testing.assert_allclose(copied.joint_lower, model.joint_lower)
        self.assertEqual(copied.joints[0].max_velocity, 1.0)
        self.assertIsNone(copied.joints[1].max_velocity)
        self.assertIsNone(copied.max_velocity)


class TestSerialChainVelocityConflicts(unittest.TestCase):
    def _direct(self, joints, max_velocity):
        return RobotModel(
            name="direct", dof=len(joints), joint_names=tuple(j.name for j in joints),
            joint_lower=None, joint_upper=None, link_lengths=np.array([]),
            home_configuration=None, max_velocity=max_velocity,
            kinematics_type="serial_chain", joints=tuple(joints),
        )

    def test_model_level_conflict_rejected(self):
        joints = (joint("j1", [0, 0, 0], 1.0), joint("j2", [0.3, 0, 0], 1.0))
        with self.assertRaises(ValidationError):
            self._direct(joints, [2.0, 2.0])

    def test_model_level_filling_missing_joint_rejected(self):
        joints = (joint("j1", [0, 0, 0], 1.0), joint("j2", [0.3, 0, 0], None))
        with self.assertRaises(ValidationError):
            self._direct(joints, [1.0, 2.0])

    def test_model_level_matching_accepted(self):
        joints = (joint("j1", [0, 0, 0], 1.0), joint("j2", [0.3, 0, 0], 2.0))
        model = self._direct(joints, [1.0, 2.0])
        np.testing.assert_allclose(model.max_velocity, [1.0, 2.0])


class TestVelocityValueValidation(unittest.TestCase):
    def test_invalid_joint_velocity_rejected(self):
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                joint("j1", [0, 0, 0], value)

    def test_invalid_planar_model_velocity_rejected(self):
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                RobotModel(
                    name="planar", dof=1, joint_names=("j1",),
                    joint_lower=[-1.0], joint_upper=[1.0], link_lengths=[0.3],
                    home_configuration=[0.0], max_velocity=[value],
                )

    def test_invalid_planning_constraint_velocity_rejected(self):
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                PlanningConstraints(max_velocity=np.array([value, 1.0]))


class TestPlanningConstraintsMerge(unittest.TestCase):
    def test_request_cannot_relax_partial_model_limit(self):
        """核心反例：j1=1.0、j2=None，请求 [2,2] -> [1,2]。"""
        model = chain(1.0, None)
        effective = PlanningConstraints(max_velocity=[2.0, 2.0]).for_model(model)
        np.testing.assert_allclose(effective.max_velocity, [1.0, 2.0])
        np.testing.assert_array_equal(effective.effective_velocity_mask(), [True, True])

    def test_request_lower_than_model_adopted(self):
        model = chain(1.0, 1.0)
        effective = PlanningConstraints(max_velocity=[0.5, 0.25]).for_model(model)
        np.testing.assert_allclose(effective.max_velocity, [0.5, 0.25])

    def test_request_higher_than_model_not_relaxed(self):
        model = chain(1.0, 1.0)
        effective = PlanningConstraints(max_velocity=[2.0, 2.0]).for_model(model)
        np.testing.assert_allclose(effective.max_velocity, [1.0, 1.0])

    def test_undefined_joint_uses_request(self):
        model = chain(None, None)
        effective = PlanningConstraints(max_velocity=[2.0, 3.0]).for_model(model)
        np.testing.assert_allclose(effective.max_velocity, [2.0, 3.0])
        np.testing.assert_array_equal(effective.effective_velocity_mask(), [True, True])

    def test_partial_without_request_keeps_known_and_masks_unknown(self):
        model = chain(1.0, None)
        effective = PlanningConstraints().for_model(model)
        velocity = effective.max_velocity
        mask = effective.effective_velocity_mask()
        self.assertIsNotNone(velocity)
        self.assertEqual(velocity[0], 1.0)
        self.assertTrue(np.isnan(velocity[1]))
        self.assertFalse(np.isinf(velocity[1]))
        self.assertNotEqual(velocity[1], 0.0)
        np.testing.assert_array_equal(mask, [True, False])

    def test_no_model_or_request_velocity_keeps_none(self):
        model = chain(None, None)
        effective = PlanningConstraints().for_model(model)
        self.assertIsNone(effective.max_velocity)
        self.assertIsNone(effective.effective_velocity_mask())

    def test_partial_merge_is_idempotent(self):
        model = chain(1.0, None)
        once = PlanningConstraints().for_model(model)
        twice = once.for_model(model)
        self.assertEqual(once.max_velocity[0], twice.max_velocity[0])
        self.assertTrue(np.isnan(twice.max_velocity[1]))
        np.testing.assert_array_equal(
            twice.effective_velocity_mask(), [True, False])

    def test_planar_revolute_compatibility(self):
        model = RobotModel.create_planar_arm()
        base = PlanningConstraints().for_model(model)
        np.testing.assert_allclose(base.max_velocity, [1.5, 1.5, 1.5])
        np.testing.assert_array_equal(base.effective_velocity_mask(), [True] * 3)
        tighter = PlanningConstraints(max_velocity=[0.5] * 3).for_model(model)
        np.testing.assert_allclose(tighter.max_velocity, [0.5] * 3)
        wider = PlanningConstraints(max_velocity=[10.0] * 3).for_model(model)
        np.testing.assert_allclose(wider.max_velocity, [1.5, 1.5, 1.5])

    def test_acceleration_request_behavior_unchanged(self):
        model = chain(1.0, None)
        effective = PlanningConstraints(max_acceleration=[2.0, 2.0]).for_model(model)
        np.testing.assert_allclose(effective.max_acceleration, [2.0, 2.0])


if __name__ == "__main__":
    unittest.main()
