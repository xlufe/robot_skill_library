"""复合技能集成测试：验证跨能力域实际调用与失败处理。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from core import Pose, RobotCapabilities, RobotModel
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


class WorkflowTestBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.adapter = MockRobotAdapter(self.model)
        self.registry = SkillRegistry()
        all_classes = (ALL_SKILL_CLASSES + ALL_WORKFLOW_CLASSES + [
            NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill,
            RotationMatrixToQuaternionSkill, QuaternionToRotationMatrixSkill,
            DecomposeTransformSkill, CoordinateTransformSkill,
            ForwardKinematicsSkill, InverseKinematicsSkill, ComputeJacobianSkill,
            CheckJointLimitsSkill, CheckReachabilitySkill,
        ])
        for cls in all_classes:
            self.registry.register(cls())
        self.context = SkillContext(
            robot_adapter=self.adapter, robot_model=self.model,
            world_state=build_mock_world_state(), source="mock",
        )
        self.executor = SkillExecutor(self.registry, self.context)
        self.assertEqual(self.registry.check_all_dependencies(), {})

    def run_workflow(self, skill_id, inputs):
        r = self.executor.execute(skill_id, inputs)
        return r


class TestCubeLift(WorkflowTestBase):
    def test_cube_lift_success(self):
        # 平面臂不具备 vertical_motion：Cube Lift 必须明确拒绝，不得虚假成功
        r = self.run_workflow("workflow.cube_lift", {"object_id": "red_cube"})
        self.assertFalse(r.success)
        self.assertIn("capability_unsupported", r.error)

    def test_cube_lift_missing_object(self):
        r = self.run_workflow("workflow.cube_lift", {"object_id": "no_such_cube"})
        self.assertFalse(r.success)
        self.assertIn("ConfigurationError", r.error_type)


class TestPickAndPlace(WorkflowTestBase):
    def test_pick_and_place_success(self):
        r = self.run_workflow("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base"),
        })
        self.assertTrue(r.success, f"{r.error} logs={r.logs}")
        self.assertTrue(r.outputs["success"])
        steps = r.outputs["steps"]
        for expected in ("perception.detect_object", "decision.select_target_object",
                         "planning.compute_grasp_pose", "execution.grasp",
                         "feedback.verify_grasp", "execution.place", "feedback.verify_placement"):
            self.assertTrue(any(expected == s or s.startswith(expected + "(") for s in steps), expected)
        self.assertLess(r.outputs["placement_error_m"], 0.01)

    def test_pick_and_place_unreachable(self):
        r = self.run_workflow("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": Pose([10.0, 10.0, 0.0]),
        })
        self.assertFalse(r.success)
        self.assertEqual(r.outputs.get("failure_reason"), "target_unreachable")
        self.assertIn("feedback.diagnose_failure", r.outputs["steps"])

    def test_pick_and_place_missing_object(self):
        r = self.run_workflow("workflow.pick_and_place", {
            "object_id": "no_such_cube", "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base"),
        })
        self.assertFalse(r.success)

    def test_diagnostics_required_only_on_failure(self):
        self.registry.unregister("feedback.diagnose_failure")
        for x, reachable in ((0.5, True), (10.0, False)):
            with self.subTest(x=x):
                result = self.run_workflow("workflow.pick_and_place", {
                    "object_id": "red_cube", "target_pose": Pose([x, 0, 0], frame_id="base"),
                })
                self.assertEqual(result.success, reachable, result.error)
                if not reachable:
                    self.assertEqual(result.error_type, "MissingSkillDependency")
                    self.assertIn("feedback.diagnose_failure", result.error)


class TestCubeStack(WorkflowTestBase):
    def use_cartesian_test_model(self):
        # 三个测试轴直接表示 XYZ。生产平面臂的模型与能力声明保持独立。
        self.context.robot_model = SimpleNamespace(
            capabilities=RobotCapabilities(cartesian_translation_axes=("x", "y", "z"),
                                           supports_vertical_motion=True),
            dof=3, max_velocity=self.model.max_velocity,
            effective_joint_limits=self.model.effective_joint_limits,
            # 执行层的关节名称/限位/新鲜度校验仍以真实适配器模型为准。
            joint_names=self.model.joint_names,
            joint_lower=self.model.joint_lower,
            joint_upper=self.model.joint_upper,
            within_limits=self.model.within_limits,
            kinematics_type="planar_revolute",
        )
        for obj in self.context.world_state.objects.values():
            obj.pose.frame_id = "base"
        self.adapter.set_objects(self.context.world_state.objects)

    def test_robot_branch_rejects_missing_place_before_motion(self):
        self.use_cartesian_test_model()
        self.registry.unregister("execution.place")
        with patch.object(self.adapter, "execute_trajectory") as move:
            result = self.run_workflow("workflow.cube_stack", {
                "source_id": "red_cube", "target_id": "green_cube",
            })
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "MissingSkillDependency")
        self.assertIn("execution.place", result.error)
        self.assertIn("robot_motion", result.error)
        move.assert_not_called()

    def test_robot_branch_calls_registered_place(self):
        self.use_cartesian_test_model()
        place = self.registry.get("execution.place")
        ik = self.registry.get("planning.solve_constrained_ik")

        def cartesian_ik(inputs, context):
            return {"joint_positions": inputs["target_pose"].position.copy(),
                    "converged": True, "status": "ok", "error_m": 0.0}

        def cartesian_fk():
            return Pose(self.adapter.get_joint_positions().values, frame_id="base")

        with (patch.object(ik, "execute", side_effect=cartesian_ik),
              patch.object(self.adapter, "get_end_effector_pose", side_effect=cartesian_fk),
              patch.object(place, "execute", wraps=place.execute) as release):
            result = self.run_workflow("workflow.cube_stack", {
                "source_id": "red_cube", "target_id": "green_cube",
            })
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["success"], result.outputs["verification"])
        release.assert_called_once()
        self.assertEqual(release.call_args.args[0]["object_id"], "red_cube")
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)

    def test_cube_stack_rejects_mixed_base_and_world_frames(self):
        from runtime.adapters.mock import TaskStateSimulator
        sim = TaskStateSimulator()
        sim.set_objects(self.context.world_state.objects)
        self.context.task_simulator = sim
        result = self.run_workflow("workflow.cube_stack", {
            "source_id": "red_cube", "target_id": "green_cube",
        })
        self.assertFalse(result.success)
        self.assertIn("坐标系", result.error)

    def test_cube_stack_success(self):
        from runtime.adapters.mock import TaskStateSimulator
        sim = TaskStateSimulator()
        for obj in self.context.world_state.objects.values():
            obj.pose.frame_id = "base"
        sim.set_objects(self.context.world_state.objects)
        self.context.task_simulator = sim
        # 任务级模拟分支直接操作模拟器，允许没有 execution.place 的注册表。
        self.registry.unregister("execution.place")
        self.assertIn("execution.place", self.registry.check_all_dependencies()["workflow.cube_stack"])
        self.assertEqual(self.registry.check_dependencies("workflow.cube_stack"), [])
        r = self.run_workflow("workflow.cube_stack", {
            "source_id": "red_cube", "target_id": "green_cube",
        })
        self.assertTrue(r.success, f"{r.error} logs={r.logs}")
        self.assertTrue(r.outputs["success"])
        self.assertEqual(r.provenance.validation_environment, "task_state_simulation")
        self.assertEqual(r.provenance.execution_mode, "task_state_simulation")
        steps = r.outputs["steps"]
        # 任务级模拟模式：步骤为模拟器调用 + 验证，明确不含运动学执行
        for expected in ("perception.detect_object", "perception.estimate_object_pose(x2)",
                         "decision.select_grasp_strategy", "simulator.task_grasp",
                         "simulator.task_move_and_place", "feedback.verify_stack"):
            self.assertIn(expected, steps)
        # 堆叠中心 = 目标中心 + 目标半高 + 源半高
        green = self.context.world_state.get_object("green_cube")
        red = self.context.world_state.get_object("red_cube")
        expected_z = (green.pose.position[2] + green.dimensions[2] / 2
                      + red.dimensions[2] / 2)
        np.testing.assert_allclose(r.outputs["stack_pose"].position[2], expected_z, atol=1e-9)

    def test_cube_stack_missing_target(self):
        r = self.run_workflow("workflow.cube_stack", {
            "source_id": "red_cube", "target_id": "no_such_cube",
        })
        self.assertFalse(r.success)


class TestWorkflowComposition(WorkflowTestBase):
    def test_all_workflows_registered(self):
        for cls in ALL_WORKFLOW_CLASSES:
            sid = cls.build_metadata().skill_id
            self.assertTrue(self.registry.contains(sid))
            self.assertIsInstance(self.registry.get_dependencies(sid), tuple)

    def test_no_single_function_shortcut(self):
        """验证复合技能不是单一大函数：steps 应包含多个不同域的技能。"""
        r = self.run_workflow("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base"),
        })
        self.assertTrue(r.success)
        domains = set(step.split(".")[0] for step in r.outputs["steps"] if "." in step)
        self.assertTrue({"perception", "decision", "planning", "execution", "feedback"}.issubset(domains), domains)


if __name__ == "__main__":
    unittest.main()
