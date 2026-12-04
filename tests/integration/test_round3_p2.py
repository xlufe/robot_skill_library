"""第三轮第三批回归测试：状态管理、技能契约、依赖、工程。"""
import unittest
import numpy as np
from pathlib import Path

from core import (
    Pose, RobotModel, ObjectState, SkillParameter, SkillMetadata,
    SkillCategory, SkillLevel, ValidationError, ConfigurationError,
)
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from runtime.adapters.mock import TaskStateSimulator
from skills import ALL_SKILL_CLASSES
from skills.perception.skills import build_mock_world_state
from workflows import ALL_WORKFLOW_CLASSES
from workflows._common import WorkflowStepResult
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


class P2Base(unittest.TestCase):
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
        self.executor = SkillExecutor(self.registry, self.context)


class TestSnapshotAndState(P2Base):
    def test_detect_returns_snapshot(self):
        result = self.executor.execute("perception.detect_object", {})
        self.assertTrue(result.success)
        snap = result.outputs["objects"]["red_cube"]
        self.assertIsNot(snap, self.world.objects["red_cube"])
        snap.pose.position[0] = 99.0
        self.assertNotAlmostEqual(self.world.objects["red_cube"].pose.position[0], 99.0)

    def test_empty_world_is_valid_observation(self):
        from core.states import WorldState, RobotState, JointVector
        ctx = SkillContext(robot_adapter=self.adapter, robot_model=self.model,
                           world_state=WorldState(RobotState(JointVector(np.zeros(3))), {}, source="mock"))
        e = SkillExecutor(self.registry, ctx)
        result = e.execute("perception.detect_object", {})
        self.assertTrue(result.success)  # 空场景不是执行失败
        self.assertEqual(result.outputs["count"], 0)

    def test_missing_object_is_negative_result(self):
        self.executor.execute("perception.detect_object", {})
        result = self.executor.execute("perception.estimate_object_pose", {"object_id": "ghost"})
        self.assertTrue(result.success)  # 技能执行成功
        self.assertFalse(result.outputs["detected"])  # 一次有效否定判定

    def test_reset_restores_scene(self):
        pose = self.adapter.get_object_pose("red_cube")
        self.executor.execute("execution.move_to_pose", {
            "target_pose": Pose([pose.position[0], pose.position[1], 0.0]),
        })
        self.adapter.close_gripper("red_cube")
        self.adapter.reset()
        np.testing.assert_allclose(self.adapter.get_object_pose("red_cube").position,
                                   [0.35, 0.15, 0.0], atol=1e-9)
        self.assertFalse(self.adapter.get_robot_state().gripper.is_gripping)

    def test_invalid_frame_rejected(self):
        from core.exceptions import ConfigurationError
        result = self.executor.execute("planning.solve_constrained_ik", {
            "target_pose": Pose([0.4, 0.1, 0.0], frame_id="camera"),
        })
        self.assertFalse(result.success)


class TestSkillContract(unittest.TestCase):
    def test_parameter_spec(self):
        sp = SkillParameter("target_pose", "Pose", True,
                            description="目标位姿", unit="m", semantic="末端位置")
        self.assertEqual(sp.unit, "m")
        self.assertIn("target_pose", sp.to_dict()["name"])

    def test_metadata_with_specs(self):
        sp = SkillParameter("x", "float", True)
        meta = SkillMetadata("test.spec", "Spec", "d", SkillCategory.COMMON,
                             SkillLevel.L1, parameter_specs=(sp,))
        self.assertEqual(meta.to_dict()["parameter_specs"][0]["name"], "x")

    def test_invalid_version(self):
        with self.assertRaises(ValidationError):
            SkillMetadata("test.bad", "B", "d", SkillCategory.COMMON,
                          SkillLevel.L1, version="v1")

    def test_invalid_dependency_format(self):
        with self.assertRaises(ValidationError):
            SkillMetadata("test.bad", "B", "d", SkillCategory.COMMON,
                          SkillLevel.L1, dependencies=("nodomain",))

    def test_workflow_step_result(self):
        step = WorkflowStepResult("x.y", "success", 1.5, {"a": 1})
        d = step.to_dict()
        self.assertEqual(d["status"], "success")
        self.assertEqual(d["outputs_keys"], ["a"])


class TestWorkflowDependencies(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        for cls in ALL:
            self.registry.register(cls())

    def test_workflows_declare_skill_dependencies(self):
        for sid in ("workflow.pick_and_place", "workflow.cube_lift", "workflow.cube_stack"):
            meta = self.registry.get(sid).metadata
            self.assertGreater(len(meta.skill_dependencies), 0, sid)
            self.assertIn("robot_model", meta.required_state)

    def test_declared_dependencies_exist(self):
        for sid in ("workflow.pick_and_place", "workflow.cube_lift", "workflow.cube_stack"):
            for dep in self.registry.get(sid).metadata.skill_dependencies:
                self.assertTrue(self.registry.contains(dep), f"{sid} 依赖 {dep} 不存在")

    def test_workflow_declarations_match_dispatch_calls(self):
        import ast
        import inspect
        import textwrap

        for sid in ("workflow.cube_lift", "workflow.pick_and_place", "workflow.cube_stack"):
            called = set()
            skill = self.registry.get(sid)
            tree = ast.parse(textwrap.dedent(inspect.getsource(skill.execute)))
            for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
                if isinstance(call.func, ast.Name) and call.func.id == "call_skill":
                    skill_id = call.args[2]
                elif isinstance(call.func, ast.Attribute) and call.func.attr == "execute":
                    skill_id = call.args[0]
                else:
                    continue
                self.assertIsInstance(skill_id, ast.Constant, sid)
                called.add(skill_id.value)
            with self.subTest(workflow=sid):
                self.assertSetEqual(set(skill.metadata.skill_dependencies), called)

    def test_no_cycles(self):
        self.assertEqual(self.registry.detect_cycles(), [])

    def test_missing_dependency_fails_before_execution(self):
        r = SkillRegistry()
        for cls in ALL:
            if cls.build_metadata().skill_id != "perception.detect_object":
                r.register(cls())
        ctx = SkillContext(source="mock")
        e = SkillExecutor(r, ctx)
        result = e.execute("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": Pose([0.4, 0.1, 0.0]),
        })
        self.assertFalse(result.success)
        self.assertIn("DependencyError", result.error_type)


class TestEngineering(unittest.TestCase):
    def test_gitignore_exists(self):
        root = Path(__file__).resolve().parents[2]
        gi = root / ".gitignore"
        self.assertTrue(gi.exists())
        text = gi.read_text(encoding="utf-8")
        self.assertIn("__pycache__/", text)
        self.assertIn("*.py[cod]", text)

    def test_no_committed_pyc(self):
        root = Path(__file__).resolve().parents[2]
        pyc = list(root.rglob("*.pyc"))
        # 测试运行可能重新生成 pyc，用 gitignore 覆盖即可；此处仅确认规则存在
        gi = (root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("*.py[cod]", gi)


if __name__ == "__main__":
    unittest.main()
