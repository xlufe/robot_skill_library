import unittest
import numpy as np

from core import JointType, RobotModel, ValidationError
from common.kinematics.core_3d import forward_kinematics_3d
from tests.unit.model_import_fixtures import read, URDF, oracle


class UrdfTests(unittest.TestCase):
    def test_folded_branch_and_limits(self):
        m = read(URDF)
        self.assertIsInstance(m, RobotModel)
        self.assertEqual(m.joint_names, ("turn", "travel"))
        self.assertEqual(m.joints[1].joint_type, JointType.PRISMATIC)
        np.testing.assert_allclose(m.joints[0].axis, [0, 2**-.5, 2**-.5])
        np.testing.assert_allclose(m.joint_lower, [-np.pi/2, -.1])
        np.testing.assert_allclose(m.joint_upper, [np.pi/2, .3])
        np.testing.assert_allclose(m.max_velocity, [1.5, .4])
        self.assertEqual((m.name, m.base_frame, m.end_effector_frame), ("fixture", "base", "tool"))
        self.assertFalse(m.capabilities.supports_grasping)
        self.assertFalse(m.capabilities.supports_vertical_motion)
        np.testing.assert_allclose(m.end_effector_offset[:3, 3], [.3, -.2, 0], atol=1e-12)
        q = np.array([.42, .23])
        pose = forward_kinematics_3d(q, m).end_effector_pose
        np.testing.assert_allclose(pose.to_transform_matrix(), oracle(q), atol=1e-12)

    def test_prismatic_subchain_unknown_velocity(self):
        m = read(URDF.replace('velocity=".4"', ''), base="arm", tip="slide")
        self.assertIsNone(m.max_velocity)
        self.assertIsNone(m.joints[0].max_velocity)
        p = forward_kinematics_3d([.1], m).end_effector_pose
        np.testing.assert_allclose(p.position, [.7, 0, 0])
        self.assertEqual(p.frame_id, "arm")

    def test_path(self):
        for base, tip in [("missing", "tool"), ("base", "missing"), ("other", "tool"),
                          ("arm", "base"), ("base", "other"), ("base", "base")]:
            with self.subTest(base=base, tip=tip), self.assertRaises(ValidationError):
                read(URDF, base, tip)

    def test_bad_graph_and_origins(self):
        for a, b in [('name="travel"', 'name="turn"'), ('name="other"', 'name="arm"'),
                     ('child link="tool"', 'child link="ghost"'),
                     ('child link="tool"', 'child link="arm"'),
                     ('parent link="base"/><child link="mount"', 'parent link="tool"/><child link="mount"'),
                     ('</robot>', '<link name="stray"/></robot>'),
                     ('xyz="0 1 1"', 'xyz="0 0 0"'), ('xyz="0 .2 0"', 'xyz="nan 1 2"')]:
            with self.subTest(b=b), self.assertRaises(ValidationError):
                read(URDF.replace(a, b))

    def test_rejected_joint_and_missing_limits(self):
        for a, b in [('revolute', 'continuous'), ('fixed', 'floating'),
                     ('lower="-.1"', ''), ('velocity=".4"', 'velocity="0"'),
                     ('upper=".3"', 'upper="-.2"'), ('<axis xyz="2 0 0"/>', '<mimic joint="turn"/>')]:
            with self.subTest(b=b), self.assertRaises(ValidationError):
                read(URDF.replace(a, b))

    def test_missing_and_malformed_xml(self):
        for xml in ['<robot', '<mujoco/>', '<!DOCTYPE robot><robot/>']:
            with self.assertRaises(ValidationError):
                read(xml)
