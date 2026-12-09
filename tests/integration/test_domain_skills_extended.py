"""五大能力域新增原子技能集成测试。

覆盖本轮补全的 16 个 L2 技能：尺寸估计、本体状态、像素反投影、点云、
技能检索、恢复决策、目标/放置位姿、笛卡尔轨迹、关节运动、夹爪原语、
场景差分、位姿验证、任务成功聚合、滑落检测。
"""
import unittest
from copy import deepcopy

import numpy as np

from core import (
    Pose, RobotModel, WorldState, ObjectState, RobotState, JointVector,
)
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from skills import ALL_SKILL_CLASSES
from skills.perception.skills import build_mock_world_state


class ExtendedSkillTestBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.adapter = MockRobotAdapter(self.model)
        self.registry = SkillRegistry()
        for cls in ALL_SKILL_CLASSES:
            self.registry.register(cls())
        self.context = SkillContext(
            robot_adapter=self.adapter,
            robot_model=self.model,
            world_state=build_mock_world_state(),
            source="mock",
        )
        self.executor = SkillExecutor(self.registry, self.context)

    def run_skill(self, skill_id, inputs=None):
        result = self.executor.execute(skill_id, inputs or {})
        self.assertTrue(result.success, f"{skill_id} 失败: {result.error}")
        return result.outputs

    def move_to_object(self, object_id):
        pose = self.adapter.get_object_pose(object_id)
        self.adapter.move_to_pose(Pose(np.array([pose.position[0], pose.position[1], 0.0])))

    def grasp_object(self, object_id):
        self.move_to_object(object_id)
        return self.run_skill("execution.grasp", {"object_id": object_id})


class TestPerceptionExtended(ExtendedSkillTestBase):
    def test_registration_integrity(self):
        self.assertEqual(len(self.registry), len(ALL_SKILL_CLASSES))
        self.assertEqual(len({s.metadata.skill_id for s in self.registry.list_all()}),
                         len(ALL_SKILL_CLASSES))
        self.assertEqual(self.registry.check_all_dependencies(), {})
        self.assertEqual(self.registry.detect_cycles(), [])

    def test_estimate_object_dimensions(self):
        self.run_skill("perception.detect_object")
        out = self.run_skill("perception.estimate_object_dimensions", {"object_id": "red_cube"})
        self.assertTrue(out["found"])
        np.testing.assert_allclose(out["dimensions_m"], [0.04, 0.04, 0.04])
        self.assertAlmostEqual(out["max_dimension_m"], 0.04)
        self.assertAlmostEqual(out["min_dimension_m"], 0.04)
        self.assertAlmostEqual(out["volume_m3"], 0.04 ** 3)
        self.assertEqual(out["source"], "mock")

    def test_estimate_missing_object_is_negative_assessment(self):
        self.run_skill("perception.detect_object")
        out = self.run_skill("perception.estimate_object_dimensions", {"object_id": "ghost"})
        self.assertFalse(out["found"])
        self.assertIsNone(out["dimensions_m"])

    def test_estimate_robot_state(self):
        out = self.run_skill("perception.estimate_robot_state")
        self.assertIsInstance(out["robot_state"], RobotState)
        self.assertEqual(len(out["joint_positions"]), self.model.dof)
        self.assertEqual(out["source"], "mock")

    def test_pixel_to_world_point(self):
        out = self.run_skill("perception.pixel_to_world_point", {
            "pixel": np.array([2.0, 3.0]), "depth_m": 2.0,
            "camera_intrinsics": {"fx": 10.0, "fy": 10.0, "cx": 5.0, "cy": 5.0},
            "camera_pose": Pose([1.0, 2.0, 3.0], frame_id="world"),
        })
        np.testing.assert_allclose(out["camera_point"], [-0.6, -0.4, 2.0])
        np.testing.assert_allclose(out["world_point"], [0.4, 1.6, 5.0])
        self.assertEqual(out["frame_id"], "world")
        self.assertEqual(out["projection_model"], "pinhole_no_distortion")

    def test_pixel_to_world_rejects_non_positive_depth(self):
        result = self.executor.execute("perception.pixel_to_world_point", {
            "pixel": np.array([0.0, 0.0]), "depth_m": 0.0,
            "camera_intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0},
            "camera_pose": Pose([0.0, 0.0, 0.0]),
        })
        self.assertFalse(result.success)
        self.assertIn(result.error_code, ("VALIDATION_ERROR", "OUT_OF_RANGE"))

    def test_depth_to_point_cloud(self):
        out = self.run_skill("perception.depth_to_point_cloud", {
            "depth_m": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "camera_intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0},
        })
        expected = np.array([[0, 0, 1], [2, 0, 2], [0, 3, 3], [4, 4, 4]], dtype=float)
        np.testing.assert_allclose(sorted(out["point_cloud"].tolist()), sorted(expected.tolist()))
        self.assertEqual(out["valid_count"], 4)
        self.assertEqual(out["frame_id"], "camera")

    def test_depth_to_point_cloud_applies_camera_pose_and_drops_invalid_depth(self):
        out = self.run_skill("perception.depth_to_point_cloud", {
            "depth_m": np.array([[1.0, 0.0], [np.nan, 2.0]]),
            "camera_intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0},
            "camera_pose": Pose([10.0, 20.0, 30.0], frame_id="world"),
        })
        self.assertEqual(out["valid_count"], 2)
        points = out["point_cloud"].tolist()
        self.assertIn([10.0, 20.0, 31.0], points)
        self.assertIn([12.0, 22.0, 32.0], points)
        self.assertEqual(out["frame_id"], "world")


class TestDecisionExtended(ExtendedSkillTestBase):
    def test_select_skill_ranks_grasp_pose(self):
        out = self.run_skill("decision.select_skill", {"task_description": "compute grasp pose"})
        self.assertEqual(out["match_mode"], "ranked")
        self.assertEqual(out["skill_id"], "planning.compute_grasp_pose")
        self.assertGreater(out["candidates"][0]["score"], 0)
        self.assertNotEqual(out["skill_id"], "decision.select_skill")

    def test_select_skill_category_filter(self):
        out = self.run_skill("decision.select_skill", {
            "task_description": "verify", "category": "feedback", "top_k": 20,
        })
        self.assertTrue(out["candidates"])
        self.assertTrue(all(c["category"] == "feedback" for c in out["candidates"]))

    def test_select_skill_no_match_is_negative_assessment(self):
        out = self.run_skill("decision.select_skill", {
            "task_description": "量子纠缠超导退相干",
        })
        self.assertEqual(out["match_mode"], "no_match")
        self.assertIsNone(out["skill_id"])
        self.assertEqual(out["candidates"], [])

    def test_select_skill_rejects_empty_query(self):
        result = self.executor.execute("decision.select_skill", {"task_description": "   "})
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")

    def test_decide_recovery_action_rules(self):
        cases = [
            ({"failed_skill_id": "planning.solve_constrained_ik", "error": "目标不可达"}, "replan"),
            ({"failed_skill_id": "execution.move_to_pose", "error": "collision 碰撞"}, "abort"),
            ({"failed_skill_id": "execution.grasp", "error": "grasp distance too large",
              "attempt": 0, "max_attempts": 2}, "retry"),
            ({"failed_skill_id": "execution.grasp", "error": "timeout",
              "attempt": 2, "max_attempts": 2}, "abort"),
        ]
        for inputs, expected in cases:
            with self.subTest(error=inputs["error"]):
                out = self.run_skill("decision.decide_recovery_action", inputs)
                self.assertEqual(out["action"], expected)

    def test_decide_recovery_rejects_invalid_budget(self):
        result = self.executor.execute("decision.decide_recovery_action", {
            "failed_skill_id": "x.y", "error": "e", "attempt": -1,
        })
        self.assertFalse(result.success)


class TestPlanningExtended(ExtendedSkillTestBase):
    def test_compute_target_pose(self):
        out = self.run_skill("planning.compute_target_pose", {
            "object_pose": Pose([0.3, 0.2, 0.0], frame_id="base"),
            "offset_m": np.array([0.01, -0.02, 0.0]),
            "approach_height_m": 0.05,
        })
        np.testing.assert_allclose(out["target_pose"].position, [0.31, 0.18, 0.05])
        self.assertEqual(out["target_pose"].frame_id, "base")

    def test_compute_target_pose_rejects_frame_conflict(self):
        result = self.executor.execute("planning.compute_target_pose", {
            "object_pose": Pose([0.3, 0.2, 0.0], frame_id="base"), "frame_id": "world",
        })
        self.assertFalse(result.success)

    def test_compute_placement_pose_on_surface(self):
        out = self.run_skill("planning.compute_placement_pose", {
            "object_state": ObjectState("cube", Pose([0.1, 0.1, 0.5]), [0.04, 0.04, 0.04]),
            "target_xy": np.array([0.4, 0.1]), "support_surface_z": 0.0,
        })
        np.testing.assert_allclose(out["placement_pose"].position, [0.4, 0.1, 0.02])
        self.assertEqual(out["placement_mode"], "on_surface")
        self.assertAlmostEqual(out["release_height_m"], -0.48)

    def test_compute_placement_pose_stack(self):
        source = ObjectState("src", Pose([0.1, 0.1, 0.5]), [0.04, 0.04, 0.04])
        target = ObjectState("tgt", Pose([0.4, 0.0, 0.02]), [0.04, 0.04, 0.04])
        out = self.run_skill("planning.compute_placement_pose", {
            "object_state": source, "stack_on": target,
        })
        np.testing.assert_allclose(out["placement_pose"].position, [0.4, 0.0, 0.06])
        self.assertEqual(out["placement_mode"], "stack")

    def test_plan_cartesian_trajectory(self):
        out = self.run_skill("planning.plan_cartesian_trajectory", {
            "start_pose": Pose([0.3, 0.0, 0.0], frame_id="base"),
            "goal_pose": Pose([0.5, 0.2, 0.0], frame_id="base"),
            "steps": 6, "duration_s": 2.0,
        })
        traj = out["trajectory"]
        self.assertEqual(traj.kind, "cartesian")
        self.assertEqual(len(traj), 6)
        np.testing.assert_allclose(traj.points[0].position, [0.3, 0.0, 0.0])
        np.testing.assert_allclose(traj.points[-1].position, [0.5, 0.2, 0.0])
        self.assertTrue(all(b > a for a, b in zip(traj.timestamps, traj.timestamps[1:])))
        self.assertGreater(out["max_step_m"], 0.0)
        self.assertGreaterEqual(out["max_orientation_step_rad"], 0.0)

    def test_plan_cartesian_trajectory_rejects_frame_mismatch(self):
        result = self.executor.execute("planning.plan_cartesian_trajectory", {
            "start_pose": Pose([0.3, 0.0, 0.0], frame_id="base"),
            "goal_pose": Pose([0.5, 0.2, 0.0], frame_id="world"),
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")

    def test_plan_cartesian_trajectory_interpolates_orientation(self):
        q0 = np.array([0.0, 0.0, 0.0, 1.0])
        q1 = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])  # 90° about z
        out = self.run_skill("planning.plan_cartesian_trajectory", {
            "start_pose": Pose([0.3, 0.0, 0.0], q0, frame_id="base"),
            "goal_pose": Pose([0.3, 0.0, 0.0], q1, frame_id="base"),
            "steps": 3,
        })
        mid = out["trajectory"].points[1].orientation
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 1.0, places=9)
        self.assertAlmostEqual(abs(float(mid[3])), np.cos(np.pi / 8), places=6)


class TestExecutionExtended(ExtendedSkillTestBase):
    def test_move_to_joints(self):
        target = np.array([0.1, 0.2, 0.05])
        out = self.run_skill("execution.move_to_joints", {"joint_positions": target})
        np.testing.assert_allclose(out["joint_positions"], target)
        np.testing.assert_allclose(self.adapter.get_joint_positions().values, target)
        self.assertEqual(out["source_of_motion"], "adapter")

    def test_move_to_joints_rejects_wrong_dimension(self):
        result = self.executor.execute("execution.move_to_joints", {
            "joint_positions": [0.1, 0.2],
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")

    def test_close_then_open_gripper(self):
        self.move_to_object("red_cube")
        closed = self.run_skill("execution.close_gripper", {"object_id": "red_cube"})
        self.assertTrue(closed["is_gripping"])
        self.assertTrue(closed["grasp"])
        self.assertEqual(closed["object_id"], "red_cube")
        opened = self.run_skill("execution.open_gripper")
        self.assertTrue(opened["released"])
        self.assertEqual(opened["released_object_id"], "red_cube")
        again = self.run_skill("execution.open_gripper")
        self.assertFalse(again["released"])

    def test_empty_close_gripper_is_not_a_grasp(self):
        out = self.run_skill("execution.close_gripper")
        self.assertFalse(out["is_gripping"])
        self.assertFalse(out["grasp"])
        self.assertIsNone(out["object_id"])

    def test_close_gripper_fails_far_from_object(self):
        result = self.executor.execute("execution.close_gripper", {"object_id": "red_cube"})
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, "VALIDATION_ERROR")


class TestFeedbackExtended(ExtendedSkillTestBase):
    def test_compare_scene_changes(self):
        before = deepcopy(self.context.world_state)
        after = deepcopy(before)
        after.objects["red_cube"].pose = Pose([0.36, 0.15, 0.0], frame_id="world")
        del after.objects["green_cube"]
        after.objects["blue_cube"] = ObjectState(
            "blue_cube", Pose([0.2, 0.2, 0.0]), [0.04, 0.04, 0.04])
        out = self.run_skill("feedback.compare_scene_changes",
                             {"before": before, "after": after, "tolerance_m": 1e-6})
        self.assertEqual([x["object_id"] for x in out["added"]], ["blue_cube"])
        self.assertEqual([x["object_id"] for x in out["removed"]], ["green_cube"])
        self.assertEqual([x["object_id"] for x in out["moved"]], ["red_cube"])
        self.assertAlmostEqual(out["moved"][0]["displacement_m"], 0.01)
        self.assertEqual(out["unchanged_count"], 0)

    def test_compare_scene_changes_no_change(self):
        before = deepcopy(self.context.world_state)
        out = self.run_skill("feedback.compare_scene_changes",
                             {"before": before, "after": deepcopy(before)})
        self.assertEqual((out["added_count"], out["removed_count"], out["moved_count"]), (0, 0, 0))
        self.assertEqual(out["unchanged_count"], len(before.objects))

    def test_verify_target_pose(self):
        target = Pose([0.4, 0.1, 0.0], frame_id="base")
        good = self.run_skill("feedback.verify_target_pose", {
            "target_pose": target, "actual_pose": Pose([0.401, 0.1, 0.0], frame_id="base"),
        })
        self.assertTrue(good["success"])
        self.assertAlmostEqual(good["position_error_m"], 0.001)
        bad = self.run_skill("feedback.verify_target_pose", {
            "target_pose": target, "actual_pose": Pose([0.5, 0.1, 0.0], frame_id="base"),
        })
        self.assertFalse(bad["success"])
        self.assertFalse(bad["within_position"])

    def test_verify_target_pose_rejects_frame_mismatch(self):
        result = self.executor.execute("feedback.verify_target_pose", {
            "target_pose": Pose([0.4, 0.1, 0.0], frame_id="base"),
            "actual_pose": Pose([0.4, 0.1, 0.0], frame_id="world"),
        })
        self.assertFalse(result.success)

    def test_evaluate_task_success(self):
        checks = [{"name": "grasp", "success": True}, {"name": "place", "success": True}]
        out = self.run_skill("feedback.evaluate_task_success", {"checks": checks})
        self.assertTrue(out["success"])
        self.assertEqual((out["total"], out["passed"], out["failed"]), (2, 2, 0))
        self.assertEqual(out["failed_checks"], [])

    def test_evaluate_task_success_required_subset(self):
        checks = [{"name": "required", "success": True},
                  {"name": "optional", "success": False}]
        out = self.run_skill("feedback.evaluate_task_success", {
            "checks": checks, "required_checks": ["required"],
        })
        self.assertTrue(out["success"])
        self.assertEqual(out["failed"], 1)
        self.assertEqual(out["failed_checks"], [])

    def test_evaluate_task_success_failure(self):
        out = self.run_skill("feedback.evaluate_task_success", {
            "checks": [{"name": "grasp", "success": False}],
        })
        self.assertFalse(out["success"])
        self.assertEqual(out["failed_checks"], ["grasp"])

    def test_evaluate_task_success_rejects_unknown_required(self):
        result = self.executor.execute("feedback.evaluate_task_success", {
            "checks": [{"name": "grasp", "success": True}],
            "required_checks": ["place"],
        })
        self.assertFalse(result.success)

    def test_detect_object_slippage_not_held(self):
        out = self.run_skill("feedback.detect_object_slippage", {
            "object_id": "red_cube", "expected_pose": Pose([0.35, 0.15, 0.0]),
        })
        self.assertFalse(out["assessable"])
        self.assertFalse(out["held"])
        self.assertFalse(out["slipped"])

    def test_detect_object_slippage_held_and_stable(self):
        self.grasp_object("red_cube")
        expected = self.adapter.get_object_pose("red_cube")
        out = self.run_skill("feedback.detect_object_slippage", {
            "object_id": "red_cube", "expected_pose": Pose(expected.position.copy(),
                                                          expected.orientation.copy(),
                                                          expected.frame_id),
        })
        self.assertTrue(out["assessable"])
        self.assertTrue(out["held"])
        self.assertFalse(out["slipped"])
        self.assertAlmostEqual(out["displacement_m"], 0.0, places=9)

    def test_detect_object_slippage_detects_offset(self):
        self.grasp_object("red_cube")
        expected = self.adapter.get_object_pose("red_cube")
        shifted = Pose(expected.position + np.array([0.02, 0.0, 0.0]),
                       expected.orientation.copy(), expected.frame_id)
        out = self.run_skill("feedback.detect_object_slippage", {
            "object_id": "red_cube", "expected_pose": shifted, "tolerance_m": 0.005,
        })
        self.assertTrue(out["slipped"])
        self.assertAlmostEqual(out["displacement_m"], 0.02)


if __name__ == "__main__":
    unittest.main()
