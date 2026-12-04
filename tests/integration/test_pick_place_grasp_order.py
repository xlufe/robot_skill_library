"""Pick-and-Place 抓取顺序与 Place 目标位姿语义回归测试。

覆盖：
1. 正常任务首次抓取成功，不触发 retry / 诊断
2. 首次抓取失败进入恢复流程
3. 重试后必须再次验证
4. 空夹爪不能 Place
5. Place 输入错误物体 ID 必须失败
6. 目标位姿与实际物体位置不一致时不能报告成功
7. 完整 Pick-and-Place 的物体位置确实发生变化
"""
import unittest
from unittest.mock import patch

import numpy as np

from core import Pose, RobotModel, ObjectState, JointVector, RobotState
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from skills import ALL_SKILL_CLASSES
from skills.execution.skills import GraspSkill, PlaceSkill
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

TARGET = Pose([0.5, 0.0, 0.0], frame_id="base")


class GraspOrderBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.adapter = MockRobotAdapter(self.model)
        self.world = build_mock_world_state()
        self.context = SkillContext(
            robot_adapter=self.adapter, robot_model=self.model,
            world_state=self.world, source="mock",
        )
        self.registry = SkillRegistry()
        for cls in ALL:
            self.registry.register(cls())

    def add_grasp_skill(self, skill_cls=GraspSkill):
        """占位：技能已在 setUp 全量注册，保留接口以兼容各测试。"""
        return None

    def executor(self):
        return SkillExecutor(self.registry, self.context)

    def place_target_in_gripper(self, target=TARGET):
        """把红方块移动到目标附近并抓取，供 Place 前置条件测试使用。"""
        self.add_grasp_skill()
        pose = self.adapter.get_object_pose("red_cube")
        e = self.executor()
        e.execute("execution.move_to_pose", {
            "target_pose": Pose([pose.position[0], pose.position[1], 0.0], frame_id="base"),
        })
        e.execute("execution.grasp", {"object_id": "red_cube"})
        goal = e.execute("planning.solve_constrained_ik", {"target_pose": target})
        traj = e.execute("planning.plan_trajectory", {
            "start_joints": self.adapter.get_joint_positions().values,
            "goal_joints": goal.outputs["joint_positions"], "steps": 5,
        })
        e.execute("execution.execute_trajectory", {"trajectory": traj.outputs["trajectory"]})


class TestGraspOrder(GraspOrderBase):
    def test_01_normal_grasp_no_retry_no_diagnosis(self):
        """正常任务第一次抓取成功，不触发 retry 或失败诊断。"""
        self.add_grasp_skill()
        result = self.executor().execute("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": TARGET,
        })
        self.assertTrue(result.success, f"{result.error} steps={result.outputs.get('steps')}")
        steps = result.outputs["steps"]
        self.assertIn("execution.grasp", steps)
        self.assertNotIn("execution.grasp(retry)", steps)
        self.assertNotIn("feedback.diagnose_failure", steps)
        # execution.grasp 必须出现在首次 verify_grasp 之前
        self.assertLess(steps.index("execution.grasp"), steps.index("feedback.verify_grasp"))
        # 抓取成功发生在轨迹执行之后
        self.assertLess(steps.index("execution.execute_trajectory(grasp)"),
                        steps.index("execution.grasp"))

    def test_02_first_grasp_failure_enters_recovery(self):
        """首次抓取失败时正确进入诊断 + 重试流程。"""
        self.add_grasp_skill()
        # 让首次 execution.grasp 失败，重试时恢复正常
        original = GraspSkill.execute
        call_state = {"count": 0}

        def flaky_execute(self_skill, inputs, context):
            call_state["count"] += 1
            if call_state["count"] == 1:
                raise ValueError("首次抓取模拟失败")
            return original(self_skill, inputs, context)

        with patch.object(GraspSkill, "execute", flaky_execute):
            result = self.executor().execute("workflow.pick_and_place", {
                "object_id": "red_cube", "target_pose": TARGET,
            })
        self.assertTrue(result.success, f"{result.error} steps={result.outputs.get('steps')}")
        steps = result.outputs["steps"]
        self.assertIn("feedback.diagnose_failure", steps)
        self.assertIn("execution.grasp(retry)", steps)
        self.assertEqual(call_state["count"], 2)

    def test_03_retry_must_reverify(self):
        """重试后必须再次验证；若重试仍失败则不得报告成功。"""
        self.add_grasp_skill()

        def always_fail(self_skill, inputs, context):
            raise ValueError("抓取始终失败")

        with patch.object(GraspSkill, "execute", always_fail):
            result = self.executor().execute("workflow.pick_and_place", {
                "object_id": "red_cube", "target_pose": TARGET,
            })
        self.assertFalse(result.success)
        self.assertEqual(result.outputs.get("failure_reason"), "grasp_failed_after_retry")
        steps = result.outputs["steps"]
        self.assertIn("feedback.verify_grasp(retry)", steps)
        # 抓取失败后不得进入放置
        self.assertNotIn("execution.place", steps)


class TestPlaceSemantics(GraspOrderBase):
    def test_04_empty_gripper_place_fails(self):
        result = self.executor().execute("execution.place", {
            "object_id": "red_cube", "target_pose": TARGET,
        })
        self.assertFalse(result.success)
        self.assertIn("夹爪为空", result.error)

    def test_05_wrong_object_id_place_fails(self):
        self.place_target_in_gripper()
        self.add_grasp_skill()
        result = self.executor().execute("execution.place", {
            "object_id": "green_cube", "target_pose": TARGET,
        })
        self.assertFalse(result.success)
        self.assertIn("不一致", result.error)

    def test_06_target_position_mismatch_rejected(self):
        """目标位姿与实际物体位置不一致时不能报告成功，也不得释放。"""
        self.place_target_in_gripper()
        self.add_grasp_skill()
        wrong_target = Pose([0.3, 0.25, 0.0], frame_id="base")
        result = self.executor().execute("execution.place", {
            "object_id": "red_cube", "target_pose": wrong_target, "tolerance_m": 0.01,
        })
        self.assertFalse(result.success)
        self.assertIn("尚未到达目标位姿", result.error)
        # 拒绝释放后仍持有物体
        self.assertTrue(self.adapter.get_robot_state().gripper.is_gripping)

    def test_06b_frame_mismatch_rejected(self):
        self.place_target_in_gripper()
        self.add_grasp_skill()
        result = self.executor().execute("execution.place", {
            "object_id": "red_cube", "target_pose": Pose([0.5, 0.0, 0.0], frame_id="camera"),
        })
        self.assertFalse(result.success)
        self.assertIn("坐标系不一致", result.error)

    def test_06c_place_uses_target_pose(self):
        """Place 真正检查目标位姿：到位后释放并返回实际误差。"""
        self.place_target_in_gripper()
        self.add_grasp_skill()
        result = self.executor().execute("execution.place", {
            "object_id": "red_cube", "target_pose": TARGET, "tolerance_m": 0.01,
        })
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["released"])
        self.assertLess(result.outputs["position_error_m"], 0.01)
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)


class TestWorkflowStateChange(GraspOrderBase):
    def test_07_object_position_really_changes(self):
        """完整 Pick-and-Place 后物体位置确实发生变化，且落在目标附近。"""
        self.add_grasp_skill()
        before = self.adapter.get_object_pose("red_cube").position.copy()
        result = self.executor().execute("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": TARGET,
        })
        self.assertTrue(result.success, f"{result.error} {result.outputs.get('steps')}")
        after = self.adapter.get_object_pose("red_cube").position
        self.assertGreater(float(np.linalg.norm(after - before)), 0.05)
        np.testing.assert_allclose(after[:2], TARGET.position[:2], atol=0.01)
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)


if __name__ == "__main__":
    unittest.main()
