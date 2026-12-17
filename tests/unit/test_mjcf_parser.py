import unittest
import numpy as np
from core import ValidationError
from common.kinematics.core_3d import forward_kinematics_3d
from tests.unit.model_import_fixtures import read, load_mjcf, MJCF, oracle


class MjcfTests(unittest.TestCase):
    def test_default_degrees_and_slide_metres(self):
        m = read(MJCF, loader=load_mjcf)
        np.testing.assert_allclose(m.joint_upper, [np.pi/2, .3])
        self.assertIsNone(m.max_velocity)
        self.assertEqual(m.joint_names, ("turn", "travel"))
        q = [.6, -.02]
        np.testing.assert_allclose(forward_kinematics_3d(q, m).end_effector_pose.to_transform_matrix(),
                                   oracle(q), atol=1e-12)

    def test_radians_and_axisangle(self):
        xml = MJCF.replace("<worldbody>", '<compiler angle="radian"/><worldbody>')
        xml = xml.replace("-90 90", "-1.5 1.5").replace('euler="90 0 0"',
                                                      'axisangle="1 0 0 1.5707963267948966"')
        m = read(xml, loader=load_mjcf)
        self.assertEqual(m.joint_upper[0], 1.5)
        np.testing.assert_allclose(forward_kinematics_3d([0, 0], m).end_effector_pose.to_transform_matrix(),
                                   oracle([0, 0]), atol=1e-12)

    def test_anchor_and_tool_offset(self):
        xml = """<mujoco model="offset"><worldbody><body name="tool" pos="0 .5 0">
          <joint name="j" pos="1 0 0" range="-180 180"/></body></worldbody></mujoco>"""
        m = read(xml, "world", loader=load_mjcf)
        for theta in [0, np.pi/2, -.5]:
            p = forward_kinematics_3d([theta], m).end_effector_pose
            np.testing.assert_allclose(p.position,
                                       [1-np.cos(theta), .5-np.sin(theta), 0], atol=1e-12)

    def test_reject_unrepresentable_and_duplicates(self):
        for a, b in [('name="turn"', 'name="turn" ref=".1"'), ('type="slide"', 'type="ball"'),
                     ('<joint name="turn"', '<joint name="extra"/><joint name="turn"'),
                     ('name="travel"', 'name="turn"'), ('name="tool"', 'name="arm"'),
                     ('range="-90 90"', ''), ('range="-90 90"', 'range="-90 90" limited="false"'),
                     ('quat="1 0 0 1"', 'quat="0 0 0 0"'), ('name="other"', 'name="other" childclass="x"')]:
            with self.subTest(b=b), self.assertRaises(ValidationError):
                read(MJCF.replace(a, b), loader=load_mjcf)

    def test_reject_unsupported_markup(self):
        for x in ['<include file="external.xml"/>', '<site/>', '<default/>', '<freejoint/>',
                  '<compiler coordinate="global"/>', '<compiler angle="grad"/>']:
            with self.subTest(x=x), self.assertRaises(ValidationError):
                read(MJCF.replace('<worldbody>', x + '<worldbody>'), loader=load_mjcf)

    def test_nonzero_anchor_before_next_joint(self):
        xml = MJCF.replace('name="turn" axis="0 1 1"', 'name="turn" pos="0 .1 0" axis="0 0 1"')
        m = read(xml, loader=load_mjcf)
        # Parent Rz(90°), hinge Rz(90°), then slide and wrist offsets.
        p = forward_kinematics_3d([np.pi/2, .1], m).end_effector_pose
        np.testing.assert_allclose(p.position, [-1.2, .5, .3], atol=1e-12)

    def test_reject_unknown_transform(self):
        for xml in [MJCF.replace('name="tool"', 'name="tool" rpy="0 0 1"'),
                    MJCF.replace('<worldbody>', '<body name="lost"/><worldbody>')]:
            with self.assertRaises(ValidationError):
                read(xml, loader=load_mjcf)
