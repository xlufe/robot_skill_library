"""第二轮 P0-C / P1-A：来源一致性与 Context 注入隔离。"""
import unittest
from dataclasses import replace, FrozenInstanceError
from types import SimpleNamespace
import numpy as np

from core import (Pose, RobotModel, RobotCapabilities, WorldState, ObjectState, RobotState,
                  JointVector, ConfigurationError, ValidationError)
from runtime.adapters.mock import TaskStateSimulator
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


class SourceContextTestBase(unittest.TestCase):
    def setUp(self):
        self.model = RobotModel.create_planar_arm()
        self.registry = SkillRegistry()
        for cls in ALL:
            self.registry.register(cls())

    def make_context(self, source="mock"):
        adapter = MockRobotAdapter(self.model)
        world = build_mock_world_state()
        return SkillContext(robot_adapter=adapter, robot_model=self.model,
                            world_state=world, source=source)


class TestSourceConsistency(SourceContextTestBase):
    def test_computation_with_hardware_context_and_no_adapter(self):
        ctx = SkillContext(source="hardware")
        executor = SkillExecutor(self.registry, ctx)
        skill = NormalizeVectorSkill()
        sid = skill.metadata.skill_id
        for args in ({"vector": np.ones(3)}, {"vector": np.zeros(3)}, {}):
            for result in (skill.run(args, ctx), executor.execute(sid, args),
                           executor.execute_validated(sid, args)):
                self.assertEqual(result.source, "mock")
                self.assertEqual(result.provenance.execution_source, "computation")
                self.assertEqual(result.provenance.adapter_source, "none")
                self.assertEqual(result.provenance.validation_environment, "computation")

    def test_observations_and_adapter_do_not_promote_calculation(self):
        for source in ("hardware", "simulation"):
            adapter = SimpleNamespace(source=source, robot_model=self.model)
            world = WorldState(RobotState(JointVector(np.zeros(3)), source=source), source=source)
            ctx = SkillContext(robot_adapter=adapter, world_state=world, source=source)
            result = SkillExecutor(self.registry, ctx).execute("perception.detect_object", {})
            self.assertTrue(result.success, result.error)
            self.assertEqual(result.provenance.execution_source, "computation")
            self.assertEqual(result.provenance.observation_source, source)
            self.assertEqual(result.provenance.adapter_source, source)
            with self.assertRaises(ConfigurationError):
                ctx.task_simulator = TaskStateSimulator()

    def test_task_state_sources_and_results(self):
        with self.assertRaises(TypeError):
            TaskStateSimulator(source="hardware")
        obj = ObjectState("box", Pose.identity(), [1, 1, 1], source="hardware")
        sim = TaskStateSimulator(objects={"box": obj})
        with self.assertRaises(AttributeError):
            sim.source = "hardware"
        for result in (sim.task_lift("box", 1), sim.task_grasp("box"),
                       sim.task_lift("box", 1), sim.task_move_and_place("box", Pose.identity())):
            self.assertEqual(result.source, "mock")
            self.assertEqual(result.outputs["execution_mode"], "task_state_simulation")
            self.assertEqual(result.provenance.validation_environment, "task_state_simulation")
        self.assertEqual(sim.get_object("box").source, "mock")
        self.assertIsNot(obj, sim.get_object("box"))

    def test_planar_capabilities_cannot_be_promoted(self):
        for caps in (RobotCapabilities(supports_vertical_motion=True),
                     RobotCapabilities(supports_orientation_control=True),
                     RobotCapabilities(cartesian_translation_axes=("x", "y", "z")),
                     TaskStateSimulator().capabilities):
            with self.assertRaises(ValidationError):
                replace(self.model, capabilities=caps)
            with self.assertRaises(ValidationError):
                self.model.capabilities = caps
        axes = ["x", "y"]
        self.model.capabilities = RobotCapabilities(cartesian_translation_axes=axes)
        axes.append("z")
        self.assertFalse(self.model.capabilities.requires("translation_z"))
        with self.assertRaises(FrozenInstanceError):
            self.model.capabilities.supports_orientation_control = True

    def test_mock_adapter_source_is_mock(self):
        self.assertEqual(MockRobotAdapter(self.model).source, "mock")

    def test_context_rejects_hardware_with_mock_adapter(self):
        with self.assertRaises(ConfigurationError) as ctx:
            self.make_context(source="hardware")
        self.assertIn("不一致", str(ctx.exception))

    def test_mock_execution_never_marked_hardware(self):
        ctx = self.make_context()
        executor = SkillExecutor(self.registry, ctx)
        for sid, inputs in [
            ("perception.detect_object", {}),
            ("execution.move_to_pose", {"target_pose": Pose([0.4, 0.1, 0.0])}),
            ("workflow.pick_and_place", {"object_id": "red_cube",
                                        "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base")}),
        ]:
            with self.subTest(skill=sid):
                result = executor.execute(sid, inputs)
                self.assertEqual(result.source, "mock")
                self.assertNotEqual(result.source, "hardware")

    def test_failed_result_keeps_mock_source(self):
        ctx = self.make_context()
        executor = SkillExecutor(self.registry, ctx)
        result = executor.execute("common.math.normalize_vector", {"vector": np.array([0.0, 0.0, 0.0])})
        self.assertFalse(result.success)
        self.assertEqual(result.source, "mock")

    def test_world_state_source_traceable(self):
        adapter = MockRobotAdapter(self.model)
        world = build_mock_world_state()
        with self.assertRaises(ConfigurationError):
            SkillContext(robot_adapter=adapter, robot_model=self.model,
                         world_state=world, source="simulation")


class TestContextInjection(SourceContextTestBase):
    def test_default_context_workflow(self):
        ctx = self.make_context()
        executor = SkillExecutor(self.registry, ctx)
        result = executor.execute("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base")})
        self.assertTrue(result.success, result.error)

    def test_custom_context_workflow(self):
        executor = SkillExecutor(self.registry)  # 默认 context
        custom = self.make_context()
        result = executor.execute("workflow.pick_and_place", {
            "object_id": "red_cube", "target_pose": Pose([0.5, 0.0, 0.0], frame_id="base"),
        }, context=custom)
        self.assertTrue(result.success, result.error)
        self.assertIs(custom.executor, executor)

    def test_two_contexts_isolated(self):
        executor = SkillExecutor(self.registry)
        ctx1, ctx2 = self.make_context(), self.make_context()
        executor.execute("perception.detect_object", {}, context=ctx1)
        self.assertEqual(len(ctx1.logs), 1)
        self.assertEqual(len(ctx2.logs), 0)
        self.assertIn("detected_objects", ctx1.data)
        self.assertEqual(ctx2.data, {})

    def test_reject_foreign_executor(self):
        e1 = SkillExecutor(self.registry)
        e2 = SkillExecutor(self.registry)
        ctx = self.make_context()
        e1.execute("perception.detect_object", {}, context=ctx)  # ctx 绑定 e1
        with self.assertRaises(ConfigurationError):
            e2.execute("perception.detect_object", {}, context=ctx)


if __name__ == "__main__":
    unittest.main()
