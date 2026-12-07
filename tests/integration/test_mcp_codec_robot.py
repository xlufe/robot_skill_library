"""MCP codec 机器人数据类型序列化与技能元数据类型完整性测试。

覆盖：
1. RobotModel 编码/解码
2. RobotCapabilities 编码/解码
3. RobotModel 内嵌 RobotCapabilities 的嵌套处理
4. 数组、关节限位、模型名称、自由度校验
5. 非法字段、错误维度、NaN、Inf 拒绝
6. 编码→解码→编码一致性
7. Pose/JointVector/Trajectory/WorldState 既有行为不变
8. 所有技能输入输出无 object 类型且类型名可解释
"""
import math
import unittest

import numpy as np

from core import (
    GripperState, JointVector, ObjectState, PlanningConstraints, Pose,
    RobotCapabilities, RobotModel, RobotState, Trajectory, ValidationError, WorldState,
)
from examples._setup import ALL_CLASSES
from robot_skill_mcp.codec import ARRAY_TYPES, DATA_TYPES, decode, encode

KNOWN_SCALARS = {"bool", "int", "float", "str", "list", "dict"}


def planar_payload():
    return encode(RobotModel.create_planar_arm())


class TestRobotCapabilitiesCodec(unittest.TestCase):
    def test_roundtrip(self):
        caps = RobotCapabilities(
            cartesian_translation_axes=("x", "y", "z"),
            supports_orientation_control=True,
            supports_vertical_motion=True,
            supports_grasping=True,
            supports_collision_checking=True,
            supports_timed_trajectory=True,
            supports_force_control=False,
            execution_mode="task_state_simulation",
        )
        encoded = encode(caps)
        self.assertEqual(encoded["$type"], "RobotCapabilities")
        self.assertEqual(encoded["cartesian_translation_axes"], ["x", "y", "z"])
        decoded = decode(encoded, "RobotCapabilities")
        self.assertIsInstance(decoded, RobotCapabilities)
        self.assertEqual(decoded.cartesian_translation_axes, ("x", "y", "z"))
        self.assertTrue(decoded.supports_vertical_motion)
        self.assertEqual(encode(decoded), encoded)

    def test_axes_become_tuple(self):
        decoded = decode({"cartesian_translation_axes": ["x", "y"]}, "RobotCapabilities")
        self.assertIsInstance(decoded.cartesian_translation_axes, tuple)

    def test_invalid_axis_rejected(self):
        with self.assertRaises(ValidationError):
            decode({"cartesian_translation_axes": ["x", "w"]}, "RobotCapabilities")

    def test_duplicate_axis_rejected(self):
        with self.assertRaises(ValidationError):
            decode({"cartesian_translation_axes": ["x", "x"]}, "RobotCapabilities")

    def test_invalid_execution_mode_rejected(self):
        with self.assertRaises(ValidationError):
            decode({"execution_mode": "magic"}, "RobotCapabilities")

    def test_unknown_field_rejected(self):
        with self.assertRaises(ValidationError):
            decode({"supports_flying": True}, "RobotCapabilities")


class TestRobotModelCodec(unittest.TestCase):
    def test_roundtrip_identity(self):
        model = RobotModel.create_planar_arm()
        first = encode(model)
        decoded = decode(first, "RobotModel")
        self.assertIsInstance(decoded, RobotModel)
        self.assertEqual(decoded.name, model.name)
        self.assertEqual(decoded.dof, model.dof)
        self.assertEqual(decoded.joint_names, tuple(model.joint_names))
        for field in ("joint_lower", "joint_upper", "link_lengths", "home_configuration"):
            self.assertIsInstance(getattr(decoded, field), np.ndarray)
            np.testing.assert_allclose(getattr(decoded, field), getattr(model, field))
        self.assertEqual(encode(decoded), first, "编码→解码→编码必须一致")

    def test_nested_capabilities_decoded(self):
        payload = planar_payload()
        self.assertEqual(payload["capabilities"]["$type"], "RobotCapabilities")
        decoded = decode(payload, "RobotModel")
        self.assertIsInstance(decoded.capabilities, RobotCapabilities)
        self.assertEqual(decoded.capabilities.cartesian_translation_axes, ("x", "y"))
        self.assertFalse(decoded.capabilities.supports_vertical_motion)

    def test_nested_capabilities_without_type_tag(self):
        """Agent 手写输入可不带 $type，仍应正确解码。"""
        payload = planar_payload()
        caps = {k: v for k, v in payload["capabilities"].items() if k != "$type"}
        payload["capabilities"] = caps
        decoded = decode(payload, "RobotModel")
        self.assertIsInstance(decoded.capabilities, RobotCapabilities)

    def test_max_velocity_none_preserved(self):
        payload = planar_payload()
        payload["max_velocity"] = None
        decoded = decode(payload, "RobotModel")
        self.assertIsNone(decoded.max_velocity)
        self.assertIsNone(encode(decoded)["max_velocity"])

    def test_max_velocity_array(self):
        payload = planar_payload()
        payload["max_velocity"] = [1.5, 1.5, 1.5]
        decoded = decode(payload, "RobotModel")
        np.testing.assert_allclose(decoded.max_velocity, [1.5, 1.5, 1.5])

    # ---------- 非法输入 ----------
    def test_unknown_field_rejected(self):
        with self.assertRaises(ValidationError):
            decode({**planar_payload(), "hacked": 1}, "RobotModel")

    def test_empty_name_rejected(self):
        with self.assertRaises(ValidationError):
            decode({**planar_payload(), "name": "   "}, "RobotModel")

    def test_non_string_name_rejected(self):
        with self.assertRaises(ValidationError):
            decode({**planar_payload(), "name": 123}, "RobotModel")

    def test_non_positive_dof_rejected(self):
        for dof in (0, -1):
            with self.subTest(dof=dof), self.assertRaises(ValidationError):
                decode({**planar_payload(), "dof": dof}, "RobotModel")

    def test_bool_dof_rejected(self):
        with self.assertRaises(ValidationError):
            decode({**planar_payload(), "dof": True}, "RobotModel")

    def test_float_dof_rejected(self):
        with self.assertRaises(ValidationError):
            decode({**planar_payload(), "dof": 3.0}, "RobotModel")

    def test_dimension_mismatch_rejected(self):
        for field in ("joint_lower", "joint_upper", "link_lengths", "home_configuration"):
            with self.subTest(field=field):
                payload = planar_payload()
                payload[field] = [0.0, 0.0]  # dof=3
                with self.assertRaises(ValidationError):
                    decode(payload, "RobotModel")

    def test_two_dimensional_array_rejected(self):
        payload = planar_payload()
        payload["joint_lower"] = [[0.0, 0.0, 0.0]]
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")

    def test_nan_rejected(self):
        for field in ("joint_lower", "joint_upper", "link_lengths", "home_configuration", "max_velocity"):
            with self.subTest(field=field):
                payload = planar_payload()
                payload[field] = [float("nan"), 0.1, 0.1]
                with self.assertRaises(ValidationError):
                    decode(payload, "RobotModel")

    def test_inf_rejected(self):
        payload = planar_payload()
        payload["link_lengths"] = [float("inf"), 0.1, 0.1]
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")

    def test_joint_limit_inversion_rejected(self):
        payload = planar_payload()
        payload["joint_lower"] = [1.0, 1.0, 1.0]
        payload["joint_upper"] = [-1.0, -1.0, -1.0]
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")

    def test_non_positive_link_length_rejected(self):
        payload = planar_payload()
        payload["link_lengths"] = [0.0, 0.1, 0.1]
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")

    def test_planar_model_with_vertical_capability_rejected(self):
        payload = planar_payload()
        payload["capabilities"] = {
            **payload["capabilities"], "supports_vertical_motion": True,
        }
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")

    def test_unsupported_kinematics_type_rejected(self):
        payload = planar_payload()
        payload["kinematics_type"] = "floating_base"
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")

    def test_joint_names_length_mismatch_rejected(self):
        payload = planar_payload()
        payload["joint_names"] = ["j1", "j2"]
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")

    def test_invalid_joint_names_rejected(self):
        payload = planar_payload()
        payload["joint_names"] = ["j1", "", "j3"]
        with self.assertRaises(ValidationError):
            decode(payload, "RobotModel")


class TestExistingTypesUnchanged(unittest.TestCase):
    """保持 Pose / JointVector / Trajectory / WorldState 既有序列化行为。"""

    def test_pose(self):
        pose = Pose([0.1, 0.2, 0.3], frame_id="base")
        encoded = encode(pose)
        self.assertEqual(encoded["$type"], "Pose")
        self.assertEqual(encoded["position"], [0.1, 0.2, 0.3])
        self.assertEqual(encoded["frame_id"], "base")
        decoded = decode(encoded, "Pose")
        self.assertIsInstance(decoded, Pose)
        np.testing.assert_allclose(decoded.position, pose.position)
        self.assertEqual(encode(decoded), encoded)

    def test_joint_vector(self):
        jv = JointVector(np.array([0.1, 0.2, 0.3]), names=("j1", "j2", "j3"))
        encoded = encode(jv)
        self.assertEqual(encoded["$type"], "JointVector")
        decoded = decode(encoded, "JointVector")
        self.assertIsInstance(decoded, JointVector)
        np.testing.assert_allclose(decoded.values, jv.values)

    def test_trajectory_joint_points(self):
        points = [JointVector(np.array([0.0, 0.0, 0.0])), JointVector(np.array([0.1, 0.1, 0.0]))]
        traj = Trajectory(points=points, kind="joint", timestamps=[0.0, 1.0])
        encoded = encode(traj)
        decoded = decode(encoded, "Trajectory")
        self.assertIsInstance(decoded, Trajectory)
        self.assertEqual(len(decoded), 2)
        self.assertIsInstance(decoded.points[0], JointVector)
        self.assertEqual(decoded.timestamps, [0.0, 1.0])

    def test_world_state(self):
        world = WorldState(
            RobotState(JointVector(np.array([0.0, 0.0, 0.0]))),
            {"red_cube": ObjectState("red_cube", Pose([0.35, 0.15, 0.0]), np.array([0.04, 0.04, 0.04]))},
            source="mock",
        )
        encoded = encode(world)
        self.assertEqual(encoded["$type"], "WorldState")
        decoded = decode(encoded, "WorldState")
        self.assertIsInstance(decoded, WorldState)
        self.assertIn("red_cube", decoded.objects)
        self.assertIsInstance(decoded.objects["red_cube"], ObjectState)

    def test_data_types_registered(self):
        self.assertIn("RobotModel", DATA_TYPES)
        self.assertIn("RobotCapabilities", DATA_TYPES)
        for name in ("Pose", "JointVector", "Trajectory", "PlanningConstraints",
                     "GripperState", "RobotState", "ObjectState", "WorldState"):
            self.assertIn(name, DATA_TYPES)


class TestSkillMetadataTypes(unittest.TestCase):
    """所有对 Agent 暴露的输入输出类型必须有明确语义，不得使用 object。"""

    def setUp(self):
        self.metas = [cls.build_metadata() for cls in ALL_CLASSES]
        self.known = KNOWN_SCALARS | set(DATA_TYPES) | ARRAY_TYPES

    def test_no_object_type(self):
        offenders = []
        for meta in self.metas:
            for direction, mapping in (("inputs", meta.inputs), ("outputs", meta.outputs)):
                for name, type_name in mapping.items():
                    if str(type_name).lower() == "object":
                        offenders.append(f"{meta.skill_id}.{direction}.{name}")
        self.assertEqual(offenders, [], f"存在无法解释的 object 类型: {offenders}")

    def test_all_types_are_explainable(self):
        unknown = {}
        for meta in self.metas:
            for direction, mapping in (("inputs", meta.inputs), ("outputs", meta.outputs)):
                for name, type_name in mapping.items():
                    if str(type_name) not in self.known:
                        unknown[f"{meta.skill_id}.{direction}.{name}"] = type_name
        self.assertEqual(unknown, {}, f"存在未登记的类型名: {unknown}")

    def test_cube_stack_stack_pose_is_pose(self):
        meta = next(m for m in self.metas if m.skill_id == "workflow.cube_stack")
        self.assertEqual(meta.outputs["stack_pose"], "Pose")

    def test_parameter_specs_use_explainable_types(self):
        for meta in self.metas:
            for spec in meta.parameter_specs:
                self.assertNotEqual(spec.type_name.lower(), "object",
                                    f"{meta.skill_id}.{spec.name}")
                self.assertIn(spec.type_name, self.known,
                              f"{meta.skill_id}.{spec.name} 类型未知: {spec.type_name}")


if __name__ == "__main__":
    unittest.main()
