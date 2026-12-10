"""五大能力域技能集成测试。"""
import unittest
import numpy as np

from core import Pose, RobotModel, WorldState, ObjectState, RobotState, JointVector
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from skills import ALL_SKILL_CLASSES
from skills.perception.skills import build_mock_world_state
from common.mathematics import (
    NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
)
from common.geometry import (
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
)
from common.kinematics import (
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
)


class DomainTestBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.adapter = MockRobotAdapter(self.model)
        self.registry = SkillRegistry()
        self.all_classes = (ALL_SKILL_CLASSES + [
            NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
            RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
            DecomposeTransformSkill, CoordinateTransformSkill,
            ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
            CheckJointLimitsSkill, CheckReachabilitySkill,
        ])
        for cls in self.all_classes:
            self.registry.register(cls())
        self.context = SkillContext(
            robot_adapter=self.adapter,
            robot_model=self.model,
            world_state=build_mock_world_state(),
            source="mock",
        )
        self.executor = SkillExecutor(self.registry, self.context)

    def run_skill(self, skill_id, inputs=None):
        r = self.executor.execute(skill_id, inputs or {})
        self.assertTrue(r.success, f"{skill_id} 失败: {r.error}")
        return r.outputs

    def test_registration_integrity(self):
        self.assertEqual(len(self.registry), len(self.all_classes))
        self.assertEqual(self.registry.check_all_dependencies(), {})
        self.assertEqual(self.registry.detect_cycles(), [])


class TestPerception(DomainTestBase):
    def test_detect_object(self):
        out = self.run_skill("perception.detect_object")
        self.assertIn("red_cube", out["objects"])
        self.assertEqual(out["source"], "mock")

    def test_estimate_object_pose(self):
        self.run_skill("perception.detect_object")
        out = self.run_skill("perception.estimate_object_pose", {"object_id": "red_cube"})
        self.assertIsInstance(out["pose"], Pose)
        self.assertEqual(out["source"], "mock")

    def test_estimate_missing_object_fails(self):
        self.executor.execute("perception.detect_object", {})
        r = self.executor.execute("perception.estimate_object_pose", {"object_id": "not_exist"})
        self.assertTrue(r.success)  # 有效否定判定，不是执行失败
        self.assertFalse(r.outputs["detected"])

    def test_get_scene_state(self):
        out = self.run_skill("perception.get_scene_state")
        self.assertIsInstance(out["world_state"], WorldState)
        self.assertTrue(out["world_state"].is_mock)


class TestDecision(DomainTestBase):
    def test_select_target_object(self):
        objects = self.run_skill("perception.detect_object")["objects"]
        out = self.run_skill("decision.select_target_object", {"objects": objects})
        self.assertEqual(out["object_id"], "green_cube")  # 排序后 green < red

    def test_select_target_by_label(self):
        objects = self.run_skill("perception.detect_object")["objects"]
        self.context.set("target_label", "red_cube")
        out = self.run_skill("decision.select_target_object", {"objects": objects})
        self.assertEqual(out["object_id"], "red_cube")

    def test_select_grasp_strategy(self):
        obj = self.context.world_state.get_object("red_cube")
        out = self.run_skill("decision.select_grasp_strategy", {"object_state": obj})
        self.assertEqual(out["strategy"], "top_grasp")

    def test_generate_task_sequence(self):
        out = self.run_skill("decision.generate_task_sequence", {"task_type": "pick_and_place"})
        self.assertGreater(len(out["sequence"]), 3)


class TestPlanning(DomainTestBase):
    def test_compute_grasp_pose(self):
        obj = self.context.world_state.get_object("red_cube")
        out = self.run_skill("planning.compute_grasp_pose", {"object_pose": obj.pose, "strategy": "top_grasp"})
        np.testing.assert_allclose(out["grasp_pose"].position[:2], obj.pose.position[:2])
        self.assertAlmostEqual(out["grasp_pose"].position[2], 0.0)
        self.assertAlmostEqual(out["approach_height_m"], 0.02)

    def test_solve_constrained_ik(self):
        out = self.run_skill("planning.solve_constrained_ik", {"target_pose": Pose([0.5, 0.2, 0.0])})
        fk = self.run_skill("common.kinematics.forward_kinematics", {"joint_positions": out["joint_positions"]})
        self.assertLess(fk["end_effector_pose"].distance_to(Pose([0.5, 0.2, 0.0])), 1e-3)

    def test_plan_trajectory(self):
        out = self.run_skill("planning.plan_trajectory", {
            "start_joints": np.zeros(3), "goal_joints": np.array([0.2, 0.3, 0.1]), "steps": 6,
        })
        self.assertEqual(len(out["trajectory"]), 6)


class TestExecutionFeedback(DomainTestBase):
    def test_move_to_pose(self):
        self.run_skill("execution.move_to_pose", {"target_pose": Pose([0.4, 0.1, 0.0])})
        self.assertLess(self.adapter.get_end_effector_pose().distance_to(Pose([0.4, 0.1, 0.0])), 1e-3)

    def test_grasp_and_verify(self):
        red = self.context.world_state.get_object("red_cube")
        target = Pose(np.array([red.pose.position[0], red.pose.position[1], 0.0]))
        self.run_skill("execution.move_to_pose", {"target_pose": target})
        self.run_skill("execution.grasp", {"object_id": "red_cube"})
        out = self.run_skill("feedback.verify_grasp", {"object_id": "red_cube"})
        self.assertTrue(out["success"])
        self.assertEqual(out["source"], "mock")

    def test_place_and_verify(self):
        target = Pose([0.5, 0.0, 0.0], frame_id="base")
        red = self.context.world_state.get_object("red_cube")
        near = Pose(np.array([red.pose.position[0], red.pose.position[1], 0.0]))
        self.run_skill("execution.move_to_pose", {"target_pose": near})
        self.run_skill("execution.grasp", {"object_id": "red_cube"})
        # 放置运动由 Planning + execute_trajectory 完成，Place 只负责释放
        start = self.adapter.get_joint_positions().values
        goal = self.run_skill("planning.solve_constrained_ik", {"target_pose": target})["joint_positions"]
        traj = self.run_skill("planning.plan_trajectory", {
            "start_joints": start, "goal_joints": goal, "steps": 5,
        })["trajectory"]
        self.run_skill("execution.execute_trajectory", {"trajectory": traj})
        self.run_skill("execution.place", {"object_id": "red_cube", "target_pose": target})
        out = self.run_skill("feedback.verify_placement", {"object_id": "red_cube", "target_pose": target, "tolerance_m": 0.01})
        self.assertTrue(out["success"])

    def test_diagnose_failure(self):
        out = self.run_skill("feedback.diagnose_failure", {
            "failed_skill_id": "planning.solve_constrained_ik", "error": "目标位姿不可达",
        })
        self.assertEqual(out["cause"], "target_unreachable")


if __name__ == "__main__":
    unittest.main()
