"""第三轮第一批回归测试：能力边界、Cube Lift、瞬移、Place、放置/堆叠验证。"""
import unittest
import numpy as np

from core import Pose, RobotModel, ObjectState, RobotCapabilities, ValidationError, ConfigurationError
from runtime import SkillRegistry, SkillExecutor, SkillContext, MockRobotAdapter
from runtime.adapters.mock import TaskStateSimulator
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


class Round3Base(unittest.TestCase):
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

    def move_near(self, oid):
        pose = self.adapter.get_object_pose(oid)
        self.executor.execute("execution.move_to_pose", {
            "target_pose": Pose([pose.position[0], pose.position[1], 0.0]),
        })


class TestCapabilities(unittest.TestCase):
    def test_planar_capabilities(self):
        caps = RobotModel.create_planar_arm().capabilities
        self.assertFalse(caps.supports_vertical_motion)
        self.assertFalse(caps.supports_orientation_control)
        self.assertEqual(caps.cartesian_translation_axes, ("x", "y"))
        self.assertEqual(caps.missing("vertical_motion"), ("vertical_motion",))
        self.assertEqual(caps.execution_mode, "kinematics")

    def test_capability_requires_translation_axis(self):
        caps = RobotCapabilities()
        self.assertTrue(caps.requires("translation_x"))
        self.assertFalse(caps.requires("translation_z"))


class TestCubeLiftBoundary(Round3Base):
    def test_planar_lift_unsupported(self):
        result = self.executor.execute("workflow.cube_lift", {"object_id": "red_cube"})
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)
        self.assertIn("capability_unsupported", result.error)
        self.assertNotIn("lift", "".join(result.outputs.get("steps", [])))

    def test_verify_lift_without_height_change_fails(self):
        self.move_near("red_cube")
        self.executor.execute("execution.grasp", {"object_id": "red_cube"})
        # 平面臂无 Z 运动：高度变化为 0，verify_lift 应失败
        result = self.executor.execute("feedback.verify_lift", {
            "object_id": "red_cube", "initial_height_m": 0.0, "required_lift_m": 0.05,
        })
        self.assertTrue(result.success)  # 验证技能本身执行成功
        self.assertFalse(result.outputs["success"])  # 判定为否
        self.assertAlmostEqual(result.outputs["height_change_m"], 0.0)

    def test_compute_lift_pose_rejected_on_planar(self):
        red = self.adapter.get_object("red_cube")
        result = self.executor.execute("planning.compute_lift_pose", {
            "object_pose": red.pose, "lift_height_m": 0.05,
        })
        self.assertFalse(result.success)
        self.assertIn("ConfigurationError", result.error_type)


class TestReleaseNoTeleport(Round3Base):
    def test_open_gripper_no_target_param(self):
        self.move_near("red_cube")
        self.executor.execute("execution.grasp", {"object_id": "red_cube"})
        before = self.adapter.get_object_pose("red_cube").position.copy()
        # open_gripper 不再接受 target_pose
        result = self.adapter.open_gripper()
        self.assertTrue(result.success)
        after = self.adapter.get_object_pose("red_cube").position
        np.testing.assert_allclose(after, before, atol=1e-9)

    def test_release_position_from_end_effector(self):
        self.move_near("green_cube")
        self.adapter.close_gripper("green_cube")
        target = Pose([0.45, 0.05, 0.0])
        self.adapter.move_to_pose(target)
        released = self.adapter.open_gripper()
        pos = self.adapter.get_object_pose("green_cube").position
        # 物体位置应由末端运动结果推导，接近末端位置
        self.assertLess(float(np.linalg.norm(pos[:2] - target.position[:2])), 1e-3)


class TestPlacePreconditions(Round3Base):
    def test_empty_gripper_place_fails(self):
        result = self.executor.execute("execution.place", {
            "object_id": "red_cube", "target_pose": Pose([0.4, 0.1, 0.0]),
        })
        self.assertFalse(result.success)
        self.assertIn("夹爪为空", result.error)

    def test_wrong_object_place_fails(self):
        self.move_near("red_cube")
        self.executor.execute("execution.grasp", {"object_id": "red_cube"})
        result = self.executor.execute("execution.place", {
            "object_id": "green_cube", "target_pose": Pose([0.4, 0.1, 0.0]),
        })
        self.assertFalse(result.success)
        self.assertIn("不一致", result.error)

    def test_grasp_failure_is_execution_failure(self):
        result = self.executor.execute("execution.grasp", {"object_id": "red_cube"})
        self.assertFalse(result.success)  # 执行失败，不是成功+grasped=False
        self.assertIn("ValidationError", result.error_type)


class TestPlaceVerificationMode(Round3Base):
    def setUp(self):
        super().setUp()
        self.actual = Pose([0.7, 0, 0], frame_id="base")
        self.adapter.set_object_pose("red_cube", self.actual)
        self.move_near("red_cube")
        self.assertTrue(self.adapter.close_gripper("red_cube").success)
        self.high_target = Pose([0.7, 0, 0.2], frame_id="base")

    def place(self, target, **options):
        return self.executor.execute("execution.place", {
            "object_id": "red_cube", "target_pose": target, **options,
        })

    def assert_rejected(self, target, message, **options):
        result = self.place(target, **options)
        self.assertFalse(result.success)
        self.assertIn(message, result.error)
        gripper = self.adapter.get_robot_state().gripper
        self.assertTrue(gripper.is_gripping)
        self.assertEqual(gripper.object_id, "red_cube")

    def test_full_3d_rejects_height_error_before_release(self):
        self.assert_rejected(self.high_target, "拒绝释放")
        self.assert_rejected(self.high_target, "拒绝释放", verification_mode="full_3d")

    def test_default_verifies_xyz_before_release(self):
        result = self.place(self.actual)
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.outputs["verification_mode"], "full_3d")
        self.assertIs(result.outputs["z_checked"], True)

    def test_explicit_xy_verifies_only_xy(self):
        result = self.place(self.high_target, verification_mode="xy_position")
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["released"])
        self.assertEqual(result.outputs["verification_mode"], "xy_position")
        self.assertIs(result.outputs["z_checked"], False)
        self.assertAlmostEqual(result.outputs["position_error_m"], 0)
        self.assertAlmostEqual(result.outputs["z_error_m"], 0.2)

    def test_mismatched_frame_keeps_gripper_closed(self):
        self.assert_rejected(Pose(self.actual.position, frame_id="world"), "坐标系不一致")

    def test_orientation_constraint_rejected_in_both_modes(self):
        target = Pose(self.actual.position, [1, 0, 0, 0], frame_id="base")
        for mode in ("full_3d", "xy_position"):
            with self.subTest(mode=mode):
                self.assert_rejected(target, "姿态约束", verification_mode=mode)

    def test_invalid_inputs_keep_gripper_closed(self):
        self.assert_rejected(self.actual.position, "有效的 Pose")
        self.assert_rejected(Pose(self.actual.position, valid=False), "有效的 Pose")
        self.assert_rejected(self.actual, "verification_mode", verification_mode="auto")


class TestPlacementVerification(Round3Base):
    def test_target_z_zero_actual_z_nonzero_fails(self):
        self.move_near("red_cube")
        self.adapter.close_gripper("red_cube")
        self.adapter.open_gripper()  # 先释放
        # 场景初始化接口设置物体高度（与技能执行隔离）
        self.adapter.set_object_pose("red_cube", Pose([0.4, 0.1, 0.2], frame_id="base"))
        result = self.executor.execute("feedback.verify_placement", {
            "object_id": "red_cube", "target_pose": Pose([0.4, 0.1, 0.0], frame_id="base"),
            "tolerance_m": 0.01, "verification_mode": "full_3d",
        })
        self.assertTrue(result.success)  # 验证技能执行成功
        self.assertFalse(result.outputs["success"])
        self.assertAlmostEqual(result.outputs["z_error_m"], 0.2, delta=1e-6)

    def test_xy_mode_ignores_z_explicitly(self):
        self.move_near("red_cube")
        self.adapter.close_gripper("red_cube")
        self.adapter.open_gripper()
        self.adapter.set_object_pose("red_cube", Pose([0.4, 0.1, 0.2], frame_id="base"))
        result = self.executor.execute("feedback.verify_placement", {
            "object_id": "red_cube", "target_pose": Pose([0.4, 0.1, 0.0], frame_id="base"),
            "tolerance_m": 0.01, "verification_mode": "xy_position",
        })
        self.assertTrue(result.outputs["success"])  # 显式 XY 模式：忽略 Z 是合法的
        self.assertEqual(result.outputs["verification_mode"], "xy_position")

    def test_invalid_verification_mode(self):
        result = self.executor.execute("feedback.verify_placement", {
            "object_id": "red_cube", "target_pose": Pose([0.4, 0.1, 0.0]),
            "verification_mode": "magic",
        })
        self.assertFalse(result.success)


class TestStackVerification(unittest.TestCase):
    def _simulator_context(self):
        model = RobotModel.create_planar_arm()
        adapter = MockRobotAdapter(model)
        world = build_mock_world_state()
        sim = TaskStateSimulator()
        sim.set_objects(world.objects)
        ctx = SkillContext(robot_adapter=adapter, robot_model=model,
                           world_state=world, source="mock", task_simulator=sim)
        r = SkillRegistry()
        for cls in ALL:
            r.register(cls())
        return ctx, SkillExecutor(r, ctx), sim

    def _contact_scene(self):
        _, executor, sim = self._simulator_context()
        base = ObjectState("base_box", Pose([0, 0, 0]), [0.01, 0.01, 0.01])
        top = ObjectState("top_box", Pose([0, 0, 0.01]), [0.01, 0.01, 0.01])
        sim.add_object(base)
        sim.add_object(top)

        def verify(**options):
            return executor.execute("feedback.verify_stack", {
                "source_id": top.object_id, "target_id": base.object_id, **options,
            })

        return top, base, verify

    def test_face_contact(self):
        _, _, verify = self._contact_scene()
        result = verify()
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.outputs["success"])
        self.assertAlmostEqual(result.outputs["vertical_gap_m"], 0)

    def test_hover_19mm_fails(self):
        top, _, verify = self._contact_scene()
        top.pose.position[2] += 0.019
        result = verify(penetration_tolerance_m=0.020)
        self.assertTrue(result.success, result.error)
        self.assertFalse(result.outputs["success"])
        self.assertAlmostEqual(result.outputs["vertical_gap_m"], 0.019)

    def test_contact_and_penetration_tolerances_are_directional(self):
        top, _, verify = self._contact_scene()
        for gap, expected in ((0.003, True), (-0.003, False)):
            with self.subTest(gap=gap):
                top.pose.position[2] = 0.01 + gap
                result = verify(contact_tolerance_m=0.004, penetration_tolerance_m=0.001,
                                tolerance_m=0.0001)
                self.assertEqual(result.outputs["success"], expected)

    def test_horizontal_overlap_requires_positive_area_on_both_axes(self):
        top, base, verify = self._contact_scene()
        for axis in (0, 1):
            for offset in (0.015, 0.01):
                with self.subTest(axis=axis, offset=offset):
                    top.pose.position[:2] = 0
                    top.pose.position[axis] = offset
                    self.assertFalse(verify().outputs["success"])
        # 同样偏移 15mm，较宽的底座与上方方块有实际重叠。
        top.pose.position[:2] = [0.015, 0]
        base.dimensions[0] = 0.03
        self.assertTrue(verify().outputs["success"])

    def test_stack_frame_mismatch_rejected(self):
        top, base, verify = self._contact_scene()
        top.pose.frame_id, base.pose.frame_id = "camera", "base"
        result = verify()
        self.assertFalse(result.success)
        self.assertIn("坐标系", result.error)

    def test_rotated_boxes_rejected(self):
        top, base, verify = self._contact_scene()
        for obj in (top, base):
            with self.subTest(object_id=obj.object_id):
                obj.pose.orientation = np.array([0, 0, 0.6, 0.8])
                result = verify()
                self.assertFalse(result.success)
                self.assertIn("旋转", result.error)
                obj.pose.orientation = np.array([0, 0, 0, -1])
        self.assertTrue(verify().outputs["success"])

    def test_invalid_dimensions_and_tolerances_rejected(self):
        top, base, verify = self._contact_scene()
        for invalid in (0, -0.01, np.nan, np.inf):
            for obj in (top, base):
                for axis in range(3):
                    with self.subTest(value=invalid, object_id=obj.object_id, axis=axis):
                        obj.dimensions[axis] = invalid
                        self.assertFalse(verify().success)
                        obj.dimensions[axis] = 0.01
            for name in ("tolerance_m", "contact_tolerance_m", "penetration_tolerance_m"):
                with self.subTest(value=invalid, tolerance=name):
                    self.assertFalse(verify(**{name: invalid}).success)

    def test_penetration_19mm_fails(self):
        ctx, executor, sim = self._simulator_context()
        green = sim.get_object("green_cube")
        h = float(green.dimensions[2])
        # 中心高度差 0.021 < 一个物体高度 0.04 → 穿透 19mm
        sim.objects["red_cube"].pose = Pose([
            green.pose.position[0], green.pose.position[1],
            green.pose.position[2] + 0.021,
        ])
        result = executor.execute("feedback.verify_stack", {
            "source_id": "red_cube", "target_id": "green_cube",
            "tolerance_m": 0.02, "penetration_tolerance_m": 0.002,
        })
        self.assertTrue(result.success)
        self.assertFalse(result.outputs["success"])
        self.assertAlmostEqual(result.outputs["penetration_m"], 0.019, delta=1e-6)

    def test_different_heights_correct(self):
        from core.states import ObjectState
        ctx, executor, sim = self._simulator_context()
        sim.add_object(ObjectState("tall", Pose([0.5, 0.0, 0.0]), [0.04, 0.04, 0.10], source="mock"))
        sim.add_object(ObjectState("small", Pose([0.5, 0.0, 0.0]), [0.04, 0.04, 0.02], source="mock"))
        expected_z = 0.0 + 0.10 / 2 + 0.02 / 2  # 0.06
        sim.objects["small"].pose = Pose([0.5, 0.0, expected_z])
        result = executor.execute("feedback.verify_stack", {
            "source_id": "small", "target_id": "tall",
            "tolerance_m": 0.005, "penetration_tolerance_m": 0.002,
        })
        self.assertTrue(result.outputs["success"], result.outputs)

    def test_same_object_rejected(self):
        ctx, executor, sim = self._simulator_context()
        result = executor.execute("feedback.verify_stack", {
            "source_id": "red_cube", "target_id": "red_cube",
        })
        self.assertFalse(result.success)

    def test_held_object_stack_fails(self):
        ctx, executor, sim = self._simulator_context()
        sim.task_grasp("red_cube")
        green = sim.get_object("green_cube")
        h = float(green.dimensions[2])
        sim.objects["red_cube"].pose = Pose([
            green.pose.position[0], green.pose.position[1], green.pose.position[2] + h,
        ])
        result = executor.execute("feedback.verify_stack", {
            "source_id": "red_cube", "target_id": "green_cube",
        })
        self.assertTrue(result.success)
        self.assertFalse(result.outputs["success"])

    def test_stack_via_simulator_marked(self):
        ctx, executor, sim = self._simulator_context()
        for obj in sim.objects.values():
            obj.pose.frame_id = "base"
        result = executor.execute("workflow.cube_stack", {
            "source_id": "red_cube", "target_id": "green_cube",
        })
        self.assertTrue(result.success, f"{result.error} {result.outputs}")
        self.assertEqual(result.outputs["execution_mode"], "task_state_simulation")
        self.assertTrue(result.outputs["verification"]["success"])


if __name__ == "__main__":
    unittest.main()
