"""Core 数据结构与约定的单元测试。"""
import unittest
import numpy as np

from core import (
    Pose, JointVector, Trajectory, PlanningConstraints, RobotModel,
    WorldState, ObjectState, RobotState, GripperState, SkillResult,
    ExecutionStatus, SkillMetadata, SkillCategory, SkillLevel, Provenance,
    ValidationError, quat_to_rotmat, rotmat_to_quat, quat_multiply,
    COORDINATE_CONVENTIONS,
)


class TestConventions(unittest.TestCase):
    def test_units(self):
        self.assertEqual(COORDINATE_CONVENTIONS["length_unit"], "m")
        self.assertEqual(COORDINATE_CONVENTIONS["angle_unit"], "rad")
        self.assertEqual(COORDINATE_CONVENTIONS["quaternion_order"], "xyzw")


class TestPose(unittest.TestCase):
    def test_roundtrip_transform(self):
        p = Pose([1.0, 2.0, 3.0], [0.0, 0.0, np.sin(np.pi/8), np.cos(np.pi/8)])
        T = p.to_transform_matrix()
        p2 = Pose.from_transform_matrix(T)
        np.testing.assert_allclose(p2.position, p.position, atol=1e-9)
        np.testing.assert_allclose(p2.orientation, p.orientation, atol=1e-9)

    def test_inverse(self):
        p = Pose([1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        p_inv = p.inverse()
        np.testing.assert_allclose(p_inv.position, [-1.0, 0.0, 0.0], atol=1e-9)

    def test_apply_point(self):
        p = Pose([1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(p.apply([0.0, 1.0, 0.0]), [1.0, 1.0, 0.0], atol=1e-9)

    def test_invalid_shape(self):
        with self.assertRaises(ValidationError):
            Pose([1.0, 2.0])


class TestQuaternion(unittest.TestCase):
    def test_rotmat_roundtrip(self):
        R = quat_to_rotmat(np.array([0.0, 0.0, np.sin(0.3), np.cos(0.3)]))
        q = rotmat_to_quat(R)
        np.testing.assert_allclose(quat_to_rotmat(q), R, atol=1e-9)

    def test_identity_multiply(self):
        q = np.array([0.0, 0.0, np.sin(0.2), np.cos(0.2)])
        identity = np.array([0.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(quat_multiply(q, identity), q, atol=1e-9)


class TestRobotModel(unittest.TestCase):
    def test_create_planar_arm(self):
        m = RobotModel.create_planar_arm(link_lengths=(0.3, 0.25))
        self.assertEqual(m.dof, 2)
        self.assertTrue(m.within_limits(np.zeros(2)))
        self.assertFalse(m.within_limits(np.array([4.0, 0.0])))

    def test_clip(self):
        m = RobotModel.create_planar_arm()
        clipped = m.clip_to_limits(np.array([10.0, -10.0, 0.0]))
        np.testing.assert_allclose(clipped[:2], [np.pi, -np.pi])


class TestConstraintsAndStates(unittest.TestCase):
    def test_constraints_from_model(self):
        m = RobotModel.create_planar_arm()
        c = PlanningConstraints.from_robot_model(m)
        self.assertEqual(len(c.joint_lower), m.dof)

    def test_invalid_constraints(self):
        with self.assertRaises(ValidationError):
            PlanningConstraints(joint_lower=np.array([1.0, 0.0]), joint_upper=np.array([0.0, 1.0]))

    def test_object_state_source(self):
        obj = ObjectState("red_cube", Pose([0.1, 0.2, 0.0]), [0.04, 0.04, 0.04], source="mock")
        self.assertTrue(obj.is_mock)
        with self.assertRaises(ValidationError):
            ObjectState("x", Pose.identity(), [0.1, 0.1, 0.1], source="hardware_camera")

    def test_world_state(self):
        obj = ObjectState("a", Pose.identity(), [0.1, 0.1, 0.1])
        rs = RobotState(JointVector(np.zeros(3)), source="mock")
        w = WorldState(rs, {"a": obj}, source="mock")
        self.assertEqual(w.list_objects(), ["a"])
        self.assertTrue(w.is_mock)


class TestSkillMetadata(unittest.TestCase):
    def test_yaml_roundtrip(self):
        meta = SkillMetadata(
            skill_id="perception.detect_object", name="Detect Object",
            description="检测物体", category=SkillCategory.PERCEPTION,
            level=SkillLevel.L2, inputs={"image": "np.ndarray"},
            outputs={"objects": "list"}, tags=["vision"],
        )
        y = meta.to_yaml()
        meta2 = SkillMetadata.from_yaml(y)
        self.assertEqual(meta2.skill_id, meta.skill_id)
        self.assertEqual(meta2.category, SkillCategory.PERCEPTION)

    def test_invalid_id(self):
        with self.assertRaises(ValidationError):
            SkillMetadata("noseparator", "n", "d", SkillCategory.COMMON, SkillLevel.L1).validate()


class TestSkillResult(unittest.TestCase):
    def test_computation_provenance_uses_offline_validation_environment(self):
        provenance = Provenance.computation()
        self.assertEqual(provenance.execution_source, "computation")
        self.assertEqual(provenance.execution_mode, "computation")
        self.assertEqual(provenance.validation_environment, "offline")

    def test_computation_keeps_mock_observation_and_adapter_sources(self):
        provenance = Provenance.computation(
            observation_source="mock",
            adapter_type="MockRobotAdapter",
            adapter_source="mock",
        )
        self.assertEqual(provenance.execution_source, "computation")
        self.assertEqual(provenance.observation_source, "mock")
        self.assertEqual(provenance.adapter_source, "mock")
        self.assertEqual(provenance.validation_environment, "offline")

    def test_success(self):
        r = SkillResult("x.success", ExecutionStatus.SUCCESS, outputs={"a": 1}, source="mock")
        self.assertTrue(r.success)
        self.assertEqual(r.to_dict()["status"], "success")

    def test_skill_result_serializes_computation_provenance(self):
        provenance = Provenance.computation(
            observation_source="mock",
            adapter_type="MockRobotAdapter",
            adapter_source="mock",
        )
        result = SkillResult(
            "common.math.normalize_vector", ExecutionStatus.SUCCESS,
            outputs={"norm": 5.0}, source="mock", provenance=provenance,
        )
        serialized = result.to_dict()["provenance"]
        self.assertEqual(serialized["execution_source"], "computation")
        self.assertEqual(serialized["observation_source"], "mock")
        self.assertEqual(serialized["validation_environment"], "offline")
        self.assertEqual(serialized["adapter_source"], "mock")

    def test_invalid_source(self):
        with self.assertRaises(Exception):
            SkillResult("x", ExecutionStatus.SUCCESS, source="real_hardware")


if __name__ == "__main__":
    unittest.main()
