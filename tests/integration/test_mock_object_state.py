"""第二轮 P0：Mock 场景物体状态管理与抓取/放置真实变更。"""
import unittest
import numpy as np

from core import Pose, RobotModel, ObjectState, WorldState, RobotState, JointVector
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from skills import ALL_SKILL_CLASSES
from skills.perception.skills import build_mock_world_state
from workflows import ALL_WORKFLOW_CLASSES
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

ALL = ALL_SKILL_CLASSES + ALL_WORKFLOW_CLASSES + [
    NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
    RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
    DecomposeTransformSkill, CoordinateTransformSkill,
    ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
    CheckJointLimitsSkill, CheckReachabilitySkill,
]


class MockStateTestBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.adapter = MockRobotAdapter(self.model)
        self.world = build_mock_world_state()
        self.adapter.set_objects(self.world.objects)
        self.context = SkillContext(
            robot_adapter=self.adapter, robot_model=self.model,
            world_state=self.world, source="mock",
        )
        self.registry = SkillRegistry()
        for cls in ALL:
            self.registry.register(cls())
        self.executor = SkillExecutor(self.registry, self.context)

    def move_to_object(self, oid):
        pose = self.adapter.get_object_pose(oid)
        target = Pose(np.array([pose.position[0], pose.position[1], 0.0]))
        res = self.executor.execute("execution.move_to_pose", {"target_pose": target})
        self.assertTrue(res.success, res.error)


class TestGraspConditions(MockStateTestBase):
    def test_cannot_grasp_far_object(self):
        # 机械臂在 home (末端 0.7,0)，红方块在 (0.35,0.15)：距离 > 0.05
        result = self.adapter.close_gripper("red_cube")
        self.assertFalse(result.success)
        self.assertIn("附近", result.error)

    def test_cannot_grasp_nonexistent_object(self):
        result = self.adapter.close_gripper("no_such_cube")
        self.assertFalse(result.success)
        self.assertIn("不存在", result.error)

    def test_grasp_success_near_object(self):
        self.move_to_object("red_cube")
        result = self.adapter.close_gripper("red_cube")
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["grasp"])

    def test_attached_after_grasp(self):
        self.move_to_object("red_cube")
        self.executor.execute("execution.grasp", {"object_id": "red_cube"})
        self.assertTrue(self.adapter.get_robot_state().gripper.is_gripping)

    def test_cannot_grasp_second_object(self):
        self.move_to_object("red_cube")
        self.adapter.close_gripper("red_cube")
        self.move_to_object("green_cube")
        result = self.adapter.close_gripper("green_cube")
        self.assertFalse(result.success)
        self.assertIn("已持有", result.error)


class TestObjectFollowsMotion(MockStateTestBase):
    def test_object_moves_with_arm(self):
        self.move_to_object("red_cube")
        self.adapter.close_gripper("red_cube")
        before = self.adapter.get_object_pose("red_cube").position.copy()
        # 移动到新位置
        target = Pose([0.45, 0.0, 0.0])
        res = self.executor.execute("execution.move_to_pose", {"target_pose": target})
        self.assertTrue(res.success, res.error)
        after = self.adapter.get_object_pose("red_cube").position
        self.assertGreater(float(np.linalg.norm(after - before)), 0.01)
        self.assertLess(float(np.linalg.norm(after[:2] - target.position[:2])), 1e-3)

    def test_release_detaches_object(self):
        self.move_to_object("red_cube")
        self.adapter.close_gripper("red_cube")
        self.adapter.open_gripper()
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)
        self.assertIsNone(self.adapter.get_robot_state().gripper.object_id)

    def test_release_places_at_target(self):
        self.move_to_object("red_cube")
        self.adapter.close_gripper("red_cube")
        target = Pose([0.5, 0.1, 0.0])
        self.adapter.move_to_pose(target)  # 物体随末端移动
        self.adapter.open_gripper()  # 释放位置由运动结果推导
        pos = self.adapter.get_object_pose("red_cube").position
        np.testing.assert_allclose(pos[:2], target.position[:2], atol=1e-3)

    def test_object_ids_not_confused(self):
        self.move_to_object("red_cube")
        self.adapter.close_gripper("red_cube")
        red_before = self.adapter.get_object_pose("red_cube").position.copy()
        green_before = self.adapter.get_object_pose("green_cube").position.copy()
        self.executor.execute("execution.move_to_pose", {"target_pose": Pose([0.5, 0.05, 0.0])})
        green_after = self.adapter.get_object_pose("green_cube").position
        np.testing.assert_allclose(green_after, green_before, atol=1e-9)
        self.assertGreater(float(np.linalg.norm(self.adapter.get_object_pose("red_cube").position - red_before)), 0.01)


class TestWorkflowRealStateChange(MockStateTestBase):
    def test_pick_and_place_changes_object_position(self):
        oid = "red_cube"
        before = self.adapter.get_object_pose(oid).position.copy()
        result = self.executor.execute("workflow.pick_and_place", {
            "object_id": oid, "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base"),
        })
        self.assertTrue(result.success, f"{result.error} steps={result.outputs.get('steps')}")
        after = self.adapter.get_object_pose(oid).position
        self.assertGreater(float(np.linalg.norm(after - before)), 0.05,
                           "Pick-and-Place 后物体位置必须真实变化")
        np.testing.assert_allclose(after[:2], [0.5, 0.0], atol=0.02)

    def test_pick_and_place_failure_not_success(self):
        result = self.executor.execute("workflow.pick_and_place", {
            "object_id": "not_exist", "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base"),
        })
        self.assertFalse(result.success)

    def test_cube_stack_real_relation(self):
        from runtime.adapters.mock import TaskStateSimulator
        sim = TaskStateSimulator()
        for obj in self.world.objects.values():
            obj.pose.frame_id = "base"
        sim.set_objects(self.world.objects)
        self.context.task_simulator = sim
        result = self.executor.execute("workflow.cube_stack", {
            "source_id": "red_cube", "target_id": "green_cube",
        })
        self.assertTrue(result.success, f"{result.error} steps={result.outputs.get('steps')}")
        stacked = self.executor.execute("feedback.verify_stack", {
            "source_id": "red_cube", "target_id": "green_cube", "tolerance_m": 0.02,
        })
        self.assertTrue(stacked.success)
        self.assertTrue(stacked.outputs["success"])
        self.assertLess(stacked.outputs["horizontal_offset_m"], 0.02)
        # 恰好接触：底面=顶面，gap=0，无穿透即为正确堆叠
        self.assertGreaterEqual(stacked.outputs["vertical_gap_m"], 0)

    def test_placement_failure_reported(self):
        # 目标不可达时不得返回成功
        result = self.executor.execute("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": Pose([10.0, 10.0, 0.0]),
        })
        self.assertFalse(result.success)
        self.assertEqual(result.outputs.get("failure_reason"), "target_unreachable")


if __name__ == "__main__":
    unittest.main()
