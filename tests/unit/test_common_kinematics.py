"""运动学技能测试：FK 数值验证、IK-FK 回代、限位、可达性。"""
import unittest
import numpy as np

from core import Pose, RobotModel
from runtime import SkillRegistry, SkillExecutor, SkillContext
from common.kinematics import (
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
)


class TestKinematicsSkills(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm(link_lengths=(0.3, 0.25, 0.15))
        self.registry = SkillRegistry()
        for cls in (ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
                    CheckJointLimitsSkill, CheckReachabilitySkill):
            self.registry.register(cls())
        self.ctx = SkillContext(robot_model=self.model)
        self.executor = SkillExecutor(self.registry, self.ctx)

    def run_skill(self, skill_id, inputs):
        r = self.executor.execute(skill_id, inputs)
        self.assertTrue(r.success, f"{skill_id} 失败: {r.error}")
        return r.outputs

    def test_fk_zero_configuration(self):
        out = self.run_skill("common.kinematics.forward_kinematics", {"joint_positions": np.zeros(3)})
        p = out["end_effector_pose"]
        np.testing.assert_allclose(p.position, [0.7, 0.0, 0.0], atol=1e-9)

    def test_fk_known_configuration(self):
        q = np.array([np.pi/2, 0.0, 0.0])
        out = self.run_skill("common.kinematics.forward_kinematics", {"joint_positions": q})
        p = out["end_effector_pose"]
        np.testing.assert_allclose(p.position, [0.0, 0.7, 0.0], atol=1e-9)

    def test_ik_fk_roundtrip(self):
        """IK 解必须通过 FK 回代验证。"""
        target = Pose([0.5, 0.2, 0.0])
        out = self.run_skill("common.kinematics.inverse_kinematics", {"target_pose": target})
        q = out["joint_positions"]
        fk_out = self.run_skill("common.kinematics.forward_kinematics", {"joint_positions": q})
        actual = fk_out["end_effector_pose"]
        self.assertLess(actual.distance_to(target), 1e-3)

    def test_ik_multiple_targets(self):
        for t in ([0.4, 0.0, 0.0], [0.0, 0.5, 0.0], [0.6, 0.35, 0.0]):
            out = self.run_skill("common.kinematics.inverse_kinematics", {"target_pose": Pose(t)})
            self.assertLess(out["error_m"], 1e-3, f"目标 {t} IK 误差过大")
            fk = self.run_skill("common.kinematics.forward_kinematics", {"joint_positions": out["joint_positions"]})
            self.assertLess(fk["end_effector_pose"].distance_to(Pose(t)), 1e-3)

    def test_jacobian_shape(self):
        out = self.run_skill("common.kinematics.compute_jacobian", {"joint_positions": np.zeros(3)})
        self.assertEqual(out["jacobian"].shape, (3, 3))

    def test_jacobian_numerical(self):
        """雅可比与有限差分数值导数一致。"""
        q = np.array([0.3, -0.2, 0.5])
        eps = 1e-6
        J = self.run_skill("common.kinematics.compute_jacobian", {"joint_positions": q})["jacobian"]
        p0 = self.run_skill("common.kinematics.forward_kinematics", {"joint_positions": q})["end_effector_pose"].position
        for i in range(3):
            q2 = q.copy(); q2[i] += eps
            p1 = self.run_skill("common.kinematics.forward_kinematics", {"joint_positions": q2})["end_effector_pose"].position
            np.testing.assert_allclose(J[:, i], (p1 - p0) / eps, atol=1e-5)

    def test_check_joint_limits(self):
        out = self.run_skill("common.kinematics.check_joint_limits", {"joint_positions": np.array([0.1, 0.2, 0.3])})
        self.assertTrue(out["within_limits"])
        out2 = self.executor.execute("common.kinematics.check_joint_limits", {"joint_positions": np.array([4.0, 0.0, 0.0])})
        self.assertFalse(out2.success)  # verify 不通过，因为超界

    def test_reachability(self):
        out = self.run_skill("common.kinematics.check_reachability", {"target_pose": Pose([0.4, 0.1, 0.0])})
        self.assertTrue(out["reachable"])
        out2 = self.run_skill("common.kinematics.check_reachability", {"target_pose": Pose([5.0, 0.0, 0.0])})
        self.assertFalse(out2["reachable"])


if __name__ == "__main__":
    unittest.main()
