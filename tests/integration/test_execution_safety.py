"""执行层安全与技能接口一致性专项测试。"""
import unittest

import numpy as np

from core import (
    ExecutionStatus, JointVector, ObjectState, PlanningConstraints, Pose,
    RobotModel, SkillResult, Trajectory,
)
from runtime import MockRobotAdapter, SkillContext, SkillExecutor, SkillRegistry
from skills import ALL_SKILL_CLASSES
from tests.integration.test_move_to_pose_verification import (
    BlindAdapter, EmptyNamesAdapter, NameFaultAdapter, PermutedNamesAdapter,
    StuckAdapter, TimestampAdapter,
)


class RecordingJointsAdapter(TimestampAdapter):
    """记录调用次数；即使目标超限也“接受”，用于证明技能在调用前拒绝。"""

    def __init__(self, model=None):
        super().__init__(model)
        self.calls = 0

    def move_to_joints(self, q, timeout_s=5.0):
        self.calls += 1
        self._q = np.asarray(q, dtype=float).copy()
        self._tick()
        return SkillResult(
            skill_id="adapter.move_to_joints", status=ExecutionStatus.SUCCESS,
            outputs={"joint_positions": self._q.copy()}, source="mock")


class TrajectoryFailAdapter(TimestampAdapter):
    def execute_trajectory(self, trajectory):
        return SkillResult.failure(
            "adapter.execute_trajectory", RuntimeError("trajectory failed"), source="mock")


class ExecutionSafetyBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.registry = SkillRegistry()
        for cls in ALL_SKILL_CLASSES:
            self.registry.register(cls())

    def executor_for(self, adapter):
        context = SkillContext(robot_adapter=adapter, robot_model=self.model, source="mock")
        return SkillExecutor(self.registry, context)

    def run_with(self, adapter, skill_id, inputs):
        return self.executor_for(adapter).execute(skill_id, inputs)


def joint_trajectory(model, targets, timestamps=None):
    points = [JointVector(np.asarray(q, dtype=float)) for q in targets]
    times = timestamps or list(range(len(targets)))
    return Trajectory(points, kind="joint", timestamps=times)


class TestMoveToJointsSafety(ExecutionSafetyBase):
    def test_normal_joint_motion(self):
        adapter = TimestampAdapter(self.model)
        target = np.array([0.1, 0.2, 0.05])
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": target})
        self.assertTrue(result.success, result.error)
        np.testing.assert_allclose(result.outputs["joint_positions"], target)
        self.assertTrue(result.outputs["verified"])
        self.assertLessEqual(result.outputs["position_error"], 1e-3)

    def test_out_of_limits_rejected_before_adapter(self):
        adapter = RecordingJointsAdapter(self.model)
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([9.0, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertEqual(adapter.calls, 0, "超限目标不得调用适配器")
        self.assertIn("限位", result.error)

    def test_reverse_joint_names_are_reordered(self):
        adapter = PermutedNamesAdapter(self.model)
        target = np.array([0.1, 0.2, 0.05])
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": target})
        self.assertTrue(result.success, result.error)
        np.testing.assert_allclose(result.outputs["joint_positions"], target)
        self.assertTrue(result.outputs["joint_order_remapped"])

    def test_duplicate_names_rejected(self):
        names = tuple(self.model.joint_names)
        adapter = NameFaultAdapter(
            self.model, state_names=(names[0], names[0], names[2]),
            joint_names=(names[0], names[0], names[2]))
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([0.1, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertIn("duplicate_names", result.error + str(result.error_details))

    def test_unknown_names_rejected(self):
        names = tuple(self.model.joint_names)
        adapter = NameFaultAdapter(
            self.model, state_names=(names[0], "unknown", names[2]),
            joint_names=(names[0], "unknown", names[2]))
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([0.1, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertIn("name_set_mismatch", result.error + str(result.error_details))

    def test_missing_names_rejected(self):
        names = tuple(self.model.joint_names)
        adapter = NameFaultAdapter(
            self.model, state_names=(names[0], names[1], "unknown"),
            joint_names=(names[0], names[1], "unknown"))
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([0.1, 0.0, 0.0])})
        self.assertFalse(result.success)

    def test_name_count_mismatch_rejected(self):
        names = tuple(self.model.joint_names)
        adapter = NameFaultAdapter(
            self.model, state_names=names[:2], joint_names=names[:2])
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([0.1, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertIn("name_count_mismatch", result.error + str(result.error_details))

    def test_empty_names_follow_adapter_order(self):
        adapter = EmptyNamesAdapter(self.model)
        target = np.array([0.1, 0.2, 0.05])
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": target})
        self.assertTrue(result.success, result.error)
        np.testing.assert_allclose(result.outputs["joint_positions"], target)
        self.assertFalse(result.outputs["joint_order_remapped"])

    def test_stale_timestamp_rejected(self):
        adapter = TimestampAdapter(self.model, advance=False)
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([0.1, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertIn("新鲜", result.error)

    def test_invalid_readback_rejected(self):
        adapter = BlindAdapter(self.model)
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([0.1, 0.0, 0.0])})
        self.assertFalse(result.success)

    def test_adapter_success_but_not_moved_rejected(self):
        adapter = StuckAdapter(self.model)
        result = self.run_with(adapter, "execution.move_to_joints",
                               {"joint_positions": np.array([0.1, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertIn("未到达", result.error)


class TestMoveToPosePlannedJointSafety(ExecutionSafetyBase):
    def test_out_of_limit_planned_q_rejected_before_adapter(self):
        adapter = RecordingJointsAdapter(self.model)
        result = self.run_with(adapter, "execution.move_to_pose", {
            "target_pose": Pose([0.4, 0.1, 0.0], frame_id="base"),
            "joint_positions": np.array([9.0, 0.0, 0.0]),
        })
        self.assertFalse(result.success)
        self.assertEqual(adapter.calls, 0)
        self.assertIn("限位", result.error)


class TestExecuteTrajectorySafety(ExecutionSafetyBase):
    def test_normal_joint_trajectory(self):
        adapter = TimestampAdapter(self.model)
        trajectory = joint_trajectory(
            self.model, [[0.0, 0.0, 0.0], [0.1, 0.1, 0.05], [0.2, 0.2, 0.1]])
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["verified"])
        np.testing.assert_allclose(result.outputs["final_target_joint_positions"],
                                   [0.2, 0.2, 0.1])

    def test_normal_cartesian_trajectory(self):
        adapter = TimestampAdapter(self.model)
        points = [Pose([x, 0.0, 0.0], frame_id="base") for x in (0.3, 0.4, 0.5)]
        trajectory = Trajectory(points, kind="cartesian", timestamps=[0.0, 0.5, 1.0],
                                frame_id="base")
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["verified"])
        self.assertLessEqual(result.outputs["position_error_m"], 0.01)

    def test_joint_dimension_mismatch_rejected(self):
        adapter = TimestampAdapter(self.model)
        trajectory = Trajectory(
            [JointVector([0.0, 0.0]), JointVector([0.1, 0.0])],
            kind="joint", timestamps=[0.0, 1.0])
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)
        self.assertIn("维度", result.error + str(result.error_details))

    def test_joint_out_of_limits_rejected(self):
        adapter = RecordingJointsAdapter(self.model)
        trajectory = joint_trajectory(
            self.model, [[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)
        self.assertIn("限位", result.error)

    def test_non_finite_joint_rejected(self):
        adapter = TimestampAdapter(self.model)
        trajectory = joint_trajectory(
            self.model, [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        trajectory.points[1].values[0] = np.nan
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)

    def test_non_increasing_timestamps_rejected(self):
        adapter = TimestampAdapter(self.model)
        trajectory = joint_trajectory(
            self.model, [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        trajectory.timestamps = [1.0, 1.0]
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)
        self.assertIn("递增", result.error)

    def test_cartesian_frame_mismatch_rejected(self):
        adapter = TimestampAdapter(self.model)
        trajectory = Trajectory(
            [Pose([0.3, 0.0, 0.0], frame_id="world"),
             Pose([0.4, 0.0, 0.0], frame_id="world")],
            kind="cartesian", timestamps=[0.0, 1.0], frame_id="base")
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)
        self.assertIn("坐标系", result.error)

    def test_cartesian_non_identity_orientation_rejected_without_capability(self):
        adapter = TimestampAdapter(self.model)
        quat = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        trajectory = Trajectory(
            [Pose([0.3, 0.0, 0.0], quat, frame_id="base"),
             Pose([0.4, 0.0, 0.0], quat, frame_id="base")],
            kind="cartesian", timestamps=[0.0, 1.0], frame_id="base")
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)
        self.assertIn("orientation_control", result.error)

    def test_adapter_failure_rejected(self):
        adapter = TrajectoryFailAdapter(self.model)
        trajectory = joint_trajectory(
            self.model, [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)
        self.assertEqual(result.error_details["stage"], "motion_execution")

    def test_adapter_success_but_endpoint_not_reached_rejected(self):
        adapter = StuckAdapter(self.model)
        trajectory = joint_trajectory(
            self.model, [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)
        self.assertIn("终点", result.error)

    def test_unreadable_state_rejected(self):
        adapter = BlindAdapter(self.model)
        trajectory = joint_trajectory(
            self.model, [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        result = self.run_with(adapter, "execution.execute_trajectory",
                               {"trajectory": trajectory})
        self.assertFalse(result.success)


class TestGraspStrategySafety(ExecutionSafetyBase):
    def setUp(self):
        super().setUp()
        self.executor = self.executor_for(MockRobotAdapter(self.model))

    def test_top_and_side_strategies(self):
        small = ObjectState("small", Pose([0.3, 0.1, 0.0]), [0.04, 0.04, 0.04])
        medium = ObjectState("medium", Pose([0.3, 0.1, 0.0]), [0.10, 0.10, 0.10])
        for obj, expected in ((small, "top_grasp"), (medium, "side_grasp")):
            result = self.executor.execute("decision.select_grasp_strategy",
                                           {"object_state": obj})
            self.assertTrue(result.success, result.error)
            self.assertEqual(result.outputs["strategy"], expected)

    def test_two_hand_strategy_explicitly_unsupported(self):
        large = ObjectState("large", Pose([0.3, 0.1, 0.0]), [0.20, 0.20, 0.20])
        result = self.executor.execute("decision.select_grasp_strategy",
                                       {"object_state": large})
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)
        self.assertIn("two_hand_grasp", result.error)

    def test_invalid_object_pose_rejected(self):
        invalid = Pose([0.3, 0.1, 0.0], frame_id="base", valid=False)
        result = self.executor.execute("planning.compute_grasp_pose",
                                       {"object_pose": invalid, "strategy": "top_grasp"})
        self.assertFalse(result.success)
        self.assertIn("ValidationError", result.error_type)

    def test_non_base_frame_rejected(self):
        camera = Pose([0.3, 0.1, 0.0], frame_id="camera")
        result = self.executor.execute("planning.compute_grasp_pose",
                                       {"object_pose": camera, "strategy": "top_grasp"})
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)
        self.assertIn("坐标系", result.error)

    def test_world_frame_preserved(self):
        world = Pose([0.3, 0.1, 0.0], frame_id="world")
        result = self.executor.execute("planning.compute_grasp_pose",
                                       {"object_pose": world, "strategy": "top_grasp"})
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["grasp_pose"].frame_id, "world")

    def test_object_rotation_rotates_local_offset(self):
        quat = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])  # 90° z
        rotated = Pose([0.4, 0.1, 0.0], quat, frame_id="base")
        result = self.executor.execute("planning.compute_grasp_pose",
                                       {"object_pose": rotated, "strategy": "side_grasp"})
        self.assertTrue(result.success, result.error)
        np.testing.assert_allclose(result.outputs["grasp_pose"].position[:2],
                                   [0.4, 0.07], atol=1e-9)
        self.assertAlmostEqual(result.outputs["object_yaw_rad"], np.pi / 2)

    def test_non_planar_orientation_rejected(self):
        quat = np.array([np.sin(0.2), 0.0, 0.0, np.cos(0.2)])
        tilted = Pose([0.4, 0.1, 0.0], quat, frame_id="base")
        result = self.executor.execute("planning.compute_grasp_pose",
                                       {"object_pose": tilted, "strategy": "top_grasp"})
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)

    def test_nonzero_z_rejected(self):
        elevated = Pose([0.4, 0.1, 0.2], frame_id="base")
        result = self.executor.execute("planning.compute_grasp_pose",
                                       {"object_pose": elevated, "strategy": "top_grasp"})
        self.assertFalse(result.success)
        self.assertIn("Z", result.error)

    def test_two_hand_grasp_pose_rejected(self):
        obj = Pose([0.4, 0.1, 0.0], frame_id="base")
        result = self.executor.execute("planning.compute_grasp_pose",
                                       {"object_pose": obj, "strategy": "two_hand_grasp"})
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)


class TestCartesianTrajectoryConstraints(ExecutionSafetyBase):
    def setUp(self):
        super().setUp()
        self.executor = self.executor_for(MockRobotAdapter(self.model))
        self.start = Pose([0.3, 0.0, 0.0], frame_id="base")
        self.goal = Pose([0.5, 0.2, 0.0], frame_id="base")

    def plan(self, constraints):
        return self.executor.execute("planning.plan_cartesian_trajectory", {
            "start_pose": self.start, "goal_pose": self.goal,
            "constraints": constraints,
        })

    def test_normal_and_report_not_requested(self):
        result = self.plan(PlanningConstraints())
        self.assertTrue(result.success, result.error)
        report = result.outputs["constraint_report"]
        for key in ("joint_limits", "velocity", "acceleration"):
            self.assertEqual(report[key], "not_requested")
        self.assertEqual(report["collision_free"], "not_requested")

    def test_velocity_constraint_explicitly_rejected(self):
        result = self.plan(PlanningConstraints(max_velocity=np.ones(3)))
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)
        self.assertIn("速度", result.error)

    def test_acceleration_constraint_explicitly_rejected(self):
        result = self.plan(PlanningConstraints(max_acceleration=np.ones(3)))
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)
        self.assertIn("加速度", result.error)

    def test_joint_limit_constraint_explicitly_rejected(self):
        result = self.plan(PlanningConstraints(joint_lower=-np.ones(3),
                                               joint_upper=np.ones(3)))
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)
        self.assertIn("关节限位", result.error)

    def test_collision_free_explicitly_rejected(self):
        result = self.plan(PlanningConstraints(collision_free=True))
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)
        self.assertIn("collision_free", result.error)


if __name__ == "__main__":
    unittest.main()
