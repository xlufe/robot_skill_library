"""Batch 1.1 URDF / MJCF 解析独立数值验证。

参考结果全部在测试内用基础矩阵运算独立构造，不调用解析器的旋转/变换工具。
对比采用同一坐标系、同一关节配置和同一 body/工具参考点。
"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from common.kinematics.core_3d import compute_jacobian_6d, forward_kinematics_3d
from core import JointType, ValidationError
from runtime.robot_models import load_mjcf, load_urdf


def read_model(xml, loader, base, tip):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.xml"
        path.write_text(xml, encoding="utf-8")
        return loader(path, base_link=base, end_effector_link=tip)


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rpy_matrix(roll, pitch, yaw):
    # URDF / 固定轴 XYZ RPY: Rz(yaw) @ Ry(pitch) @ Rx(roll)
    return rz(yaw) @ ry(pitch) @ rx(roll)


def axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle) * K + (1. - np.cos(angle)) * (K @ K)


def transform(position=(0., 0., 0.), rotation=None):
    T = np.eye(4)
    T[:3, :3] = np.eye(3) if rotation is None else rotation
    T[:3, 3] = position
    return T


def translate(position):
    return transform(position)


def quat_wxyz_matrix(w, x, y, z):
    q = np.asarray([w, x, y, z], dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mjcf_euler_matrix(angles, sequence="xyz"):
    # 小写为随体（内在）顺序右乘，大写为固定轴顺序左乘。
    R = np.eye(3)
    rotations = {"x": rx, "y": ry, "z": rz}
    for axis, angle in zip(sequence, angles):
        M = rotations[axis.lower()](angle)
        R = R @ M if axis.islower() else M @ R
    return R


def rotation_angle(Ra, Rb):
    """SO(3) 相对旋转角，对矩阵/四元数符号不敏感。"""
    D = Ra.T @ Rb
    cos_theta = float(np.clip((np.trace(D) - 1.) / 2., -1., 1.))
    vee = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2.
    return float(np.arctan2(np.linalg.norm(vee), cos_theta))


def quat_angle(q1, q2):
    """四元数夹角，显式用 |dot| 处理 q 与 -q 同一旋转。"""
    a = np.asarray(q1, dtype=float)
    b = np.asarray(q2, dtype=float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return float(2. * np.arccos(np.clip(abs(float(a @ b)), -1., 1.)))


def central_difference_transform(fk_fn, q, step=1e-6):
    T = fk_fn(q)
    J = np.zeros((6, len(q)))
    for i in range(len(q)):
        dq = np.zeros(len(q))
        dq[i] = step
        dT = (fk_fn(q + dq) - fk_fn(q - dq)) / (2 * step)
        omega_skew = dT[:3, :3] @ T[:3, :3].T
        J[:3, i] = dT[:3, 3]
        J[3:, i] = [omega_skew[2, 1], omega_skew[0, 2], omega_skew[1, 0]]
    return J


URDF_MODEL = """<robot name="numeric_chain">
<link name="base"/><link name="fixed_a"/><link name="fixed_b"/>
<link name="j1_link"/><link name="j2_link"/><link name="tool"/><link name="side"/>
<joint name="fixed_0" type="fixed"><parent link="base"/><child link="fixed_a"/>
<origin xyz="0.12 -0.05 0.20" rpy="0.3 -0.4 0.5"/></joint>
<joint name="fixed_1" type="fixed"><parent link="fixed_a"/><child link="fixed_b"/>
<origin xyz="-0.07 0.11 0.03" rpy="-0.2 0.25 -0.15"/></joint>
<joint name="shoulder" type="revolute"><parent link="fixed_b"/><child link="j1_link"/>
<origin xyz="0.20 0.10 -0.05" rpy="0.2 0.1 -0.3"/><axis xyz="1 2 2"/>
<limit lower="-1.2" upper="1.4" velocity="1.7"/></joint>
<joint name="extend" type="prismatic"><parent link="j1_link"/><child link="j2_link"/>
<origin xyz="0.15 -0.08 0.22" rpy="-0.15 0.35 0.25"/><axis xyz="0 -1 1"/>
<limit lower="-0.2" upper="0.35" velocity="0.6"/></joint>
<joint name="tool_fixed" type="fixed"><parent link="j2_link"/><child link="tool"/>
<origin xyz="0.05 0.02 0.18" rpy="0.4 -0.2 0.6"/></joint>
<joint name="side_fixed" type="fixed"><parent link="base"/><child link="side"/>
<origin xyz="1 1 1"/></joint>
</robot>"""

URDF_FIXED_PARTS = {
    "fixed_0": (([.12, -.05, .20]), rpy_matrix(.3, -.4, .5)),
    "fixed_1": (([-.07, .11, .03]), rpy_matrix(-.2, .25, -.15)),
    "j1": (([.20, .10, -.05]), rpy_matrix(.2, .1, -.3)),
    "j2": (([.15, -.08, .22]), rpy_matrix(-.15, .35, .25)),
    "tool": (([.05, .02, .18]), rpy_matrix(.4, -.2, .6)),
}


def urdf_oracle(q):
    t0, R0 = URDF_FIXED_PARTS["fixed_0"]
    t1, R1 = URDF_FIXED_PARTS["fixed_1"]
    tj1, Rj1 = URDF_FIXED_PARTS["j1"]
    tj2, Rj2 = URDF_FIXED_PARTS["j2"]
    tt, Rt = URDF_FIXED_PARTS["tool"]
    axis1 = np.array([1., 2., 2.]) / 3.
    axis2 = np.array([0., -1., 1.]) / np.sqrt(2.)
    return (translate(t0) @ transform(rotation=R0)
            @ translate(t1) @ transform(rotation=R1)
            @ translate(tj1) @ transform(rotation=Rj1)
            @ transform(rotation=axis_rotation(axis1, q[0]))
            @ translate(tj2) @ transform(rotation=Rj2)
            @ translate(axis2 * q[1])
            @ translate(tt) @ transform(rotation=Rt))


MJCF_BASE_POS = (0.3, -0.2, 0.5)
MJCF_BASE_QUAT = (0.9, 0.1, -0.2, 0.3)
MJCF_ARM_POS = (0.2, 0.15, -0.1)
MJCF_ARM_EULER = (20., 30., 40.)  # degree, default angle
MJCF_HINGE_POS = (0.03, -0.04, 0.05)
MJCF_HINGE_AXIS = (1., 2., 2.)
MJCF_SLIDE_POS = (-0.02, 0.03, 0.04)
MJCF_SLIDE_AXIS = (0., -1., 1.)
MJCF_SLIDER_POS = (0.25, -0.1, 0.18)
MJCF_SLIDER_QUAT = (0.8, 0.2, 0.3, 0.1)
MJCF_TOOL_POS = (-0.05, 0.12, 0.09)
MJCF_TOOL_EULER = (10., -15., 25.)
MJCF_BASE_TRANSFORM = translate(MJCF_BASE_POS) @ transform(
    rotation=quat_wxyz_matrix(*MJCF_BASE_QUAT))

MJCF_MODEL = f"""<mujoco model="numeric_mjcf">
<worldbody>
 <body name="base" pos="{MJCF_BASE_POS[0]} {MJCF_BASE_POS[1]} {MJCF_BASE_POS[2]}"
       quat="{MJCF_BASE_QUAT[0]} {MJCF_BASE_QUAT[1]} {MJCF_BASE_QUAT[2]} {MJCF_BASE_QUAT[3]}">
  <body name="arm" pos="{MJCF_ARM_POS[0]} {MJCF_ARM_POS[1]} {MJCF_ARM_POS[2]}"
        euler="{MJCF_ARM_EULER[0]} {MJCF_ARM_EULER[1]} {MJCF_ARM_EULER[2]}">
   <joint name="hinge" type="hinge" pos="{MJCF_HINGE_POS[0]} {MJCF_HINGE_POS[1]} {MJCF_HINGE_POS[2]}"
          axis="{MJCF_HINGE_AXIS[0]} {MJCF_HINGE_AXIS[1]} {MJCF_HINGE_AXIS[2]}" range="-90 90"/>
   <body name="slider" pos="{MJCF_SLIDER_POS[0]} {MJCF_SLIDER_POS[1]} {MJCF_SLIDER_POS[2]}"
         quat="{MJCF_SLIDER_QUAT[0]} {MJCF_SLIDER_QUAT[1]} {MJCF_SLIDER_QUAT[2]} {MJCF_SLIDER_QUAT[3]}">
    <joint name="slide" type="slide" pos="{MJCF_SLIDE_POS[0]} {MJCF_SLIDE_POS[1]} {MJCF_SLIDE_POS[2]}"
           axis="{MJCF_SLIDE_AXIS[0]} {MJCF_SLIDE_AXIS[1]} {MJCF_SLIDE_AXIS[2]}" range="-0.2 0.3"/>
    <body name="tool" pos="{MJCF_TOOL_POS[0]} {MJCF_TOOL_POS[1]} {MJCF_TOOL_POS[2]}"
          euler="{MJCF_TOOL_EULER[0]} {MJCF_TOOL_EULER[1]} {MJCF_TOOL_EULER[2]}"/>
   </body>
  </body>
 </body>
</worldbody>
</mujoco>"""


def mjcf_oracle(q, scale=np.pi / 180.):
    T_arm = translate(MJCF_ARM_POS) @ transform(
        rotation=mjcf_euler_matrix(np.asarray(MJCF_ARM_EULER) * scale, "xyz"))
    T_hinge = (T_arm @ translate(MJCF_HINGE_POS)
               @ transform(rotation=axis_rotation(MJCF_HINGE_AXIS, q[0]))
               @ translate(-np.asarray(MJCF_HINGE_POS)))
    T_slider_body = translate(MJCF_SLIDER_POS) @ transform(
        rotation=quat_wxyz_matrix(*MJCF_SLIDER_QUAT))
    axis2 = np.asarray(MJCF_SLIDE_AXIS) / np.linalg.norm(MJCF_SLIDE_AXIS)
    T_slide = (T_slider_body @ translate(MJCF_SLIDE_POS)
               @ translate(axis2 * q[1]) @ translate(-np.asarray(MJCF_SLIDE_POS)))
    T_tool = translate(MJCF_TOOL_POS) @ transform(
        rotation=mjcf_euler_matrix(np.asarray(MJCF_TOOL_EULER) * scale, "xyz"))
    return MJCF_BASE_TRANSFORM @ T_hinge @ T_slide @ T_tool


class UrdfNumericTests(unittest.TestCase):
    def setUp(self):
        self.model = read_model(URDF_MODEL, load_urdf, "base", "tool")

    def test_chain_structure_names_limits_and_velocity(self):
        m = self.model
        self.assertEqual(m.joint_names, ("shoulder", "extend"))
        self.assertEqual([j.name for j in m.joints], ["shoulder", "extend"])
        self.assertEqual(m.joints[0].joint_type, JointType.REVOLUTE)
        self.assertEqual(m.joints[1].joint_type, JointType.PRISMATIC)
        np.testing.assert_allclose(m.joints[0].axis, [1 / 3, 2 / 3, 2 / 3], atol=1e-15)
        np.testing.assert_allclose(m.joints[1].axis, [0., -2 ** -.5, 2 ** -.5], atol=1e-15)
        np.testing.assert_allclose(m.joint_lower, [-1.2, -0.2], atol=0)
        np.testing.assert_allclose(m.joint_upper, [1.4, 0.35], atol=0)
        np.testing.assert_allclose(m.max_velocity, [1.7, 0.6], atol=0)
        np.testing.assert_allclose(m.home_configuration, [0., 0.], atol=0)
        self.assertEqual((m.name, m.base_frame, m.end_effector_frame),
                         ("numeric_chain", "base", "tool"))
        self.assertFalse(m.capabilities.supports_grasping)
        tt, Rt = URDF_FIXED_PARTS["tool"]
        np.testing.assert_allclose(m.end_effector_offset,
                                   translate(tt) @ transform(rotation=Rt), atol=1e-14)

    def test_fk_matches_independent_matrix_chain(self):
        configs = [[0., 0.], [0.4, -0.1], [-1.1, 0.33], [1.4, -0.2], [0.77, 0.12]]
        max_pos = max_rot = 0.
        for q in configs:
            with self.subTest(q=q):
                fk = forward_kinematics_3d(q, self.model).end_effector_pose
                actual = fk.to_transform_matrix()
                expected = urdf_oracle(np.asarray(q))
                pos_err = float(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
                rot_err = rotation_angle(expected[:3, :3], actual[:3, :3])
                max_pos, max_rot = max(max_pos, pos_err), max(max_rot, rot_err)
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
                self.assertEqual(fk.frame_id, "base")
        self.assertLess(max_pos, 1e-12)
        self.assertLess(max_rot, 1e-12)

    def test_jacobian_matches_central_difference(self):
        step = 1e-6
        for q in ([0.2, 0.05], [-0.9, -0.12]):
            with self.subTest(q=q):
                J = compute_jacobian_6d(q, self.model)["jacobian"]
                Jfd = central_difference_transform(urdf_oracle, np.asarray(q), step)
                np.testing.assert_allclose(J, Jfd, atol=5e-9, rtol=0)

    def test_home_clips_to_limits_and_missing_velocity_preserved(self):
        xml = """<robot name="limits"><link name="base"/><link name="mid"/><link name="tool"/>
        <joint name="a" type="revolute"><parent link="base"/><child link="mid"/>
        <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
        <limit lower="0.2" upper="1.0"/></joint>
        <joint name="b" type="prismatic"><parent link="mid"/><child link="tool"/>
        <origin xyz="0.3 0 0"/><axis xyz="1 0 0"/>
        <limit lower="-0.5" upper="-0.1" velocity="0.25"/></joint></robot>"""
        m = read_model(xml, load_urdf, "base", "tool")
        np.testing.assert_allclose(m.home_configuration, [0.2, -0.1], atol=0)
        self.assertIsNone(m.max_velocity)
        self.assertEqual(m.joints[0].max_velocity, None)
        self.assertEqual(m.joints[1].max_velocity, 0.25)


class MjcfNumericTests(unittest.TestCase):
    def test_structure_angle_default_and_limits(self):
        m = read_model(MJCF_MODEL, load_mjcf, "base", "tool")
        self.assertEqual(m.joint_names, ("hinge", "slide"))
        self.assertEqual(m.joints[0].joint_type, JointType.REVOLUTE)
        self.assertEqual(m.joints[1].joint_type, JointType.PRISMATIC)
        np.testing.assert_allclose(m.joint_lower, [-np.pi / 2, -0.2], atol=1e-15)
        np.testing.assert_allclose(m.joint_upper, [np.pi / 2, 0.3], atol=1e-15)
        self.assertIsNone(m.max_velocity)
        self.assertEqual((m.base_frame, m.end_effector_frame), ("base", "tool"))
        # 默认 compiler.angle=degree：body 旋转与 hinge range 均按度转弧度。
        self.assertAlmostEqual(m.joint_upper[0], np.pi / 2, places=15)
        self.assertAlmostEqual(m.joint_upper[1], 0.3, places=15)

    def test_quat_wxyz_to_xyzw_and_default_base_relative_fk(self):
        m = read_model(MJCF_MODEL, load_mjcf, "base", "tool")
        configs = [[0., 0.], [0.5, 0.1], [-1.2, -0.15], [1.3, 0.25]]
        for q in configs:
            with self.subTest(q=q):
                actual = forward_kinematics_3d(q, m).end_effector_pose.to_transform_matrix()
                expected = np.linalg.inv(MJCF_BASE_TRANSFORM) @ mjcf_oracle(q)
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        quat_xml = """<mujoco model="q"><worldbody>
        <body name="base"><body name="arm" pos="0.1 0.2 0.3" quat="0.8 -0.1 0.2 0.3">
        <joint name="j" axis="0 0 1" range="-90 90"/>
        <body name="tool" pos="0.2 0 0"/></body></body>
        </worldbody></mujoco>"""
        q_model = read_model(quat_xml, load_mjcf, "base", "tool")
        q_wxyz = np.array([0.8, -0.1, 0.2, 0.3])
        q_xyzw = q_wxyz[[1, 2, 3, 0]] / np.linalg.norm(q_wxyz)
        np.testing.assert_allclose(q_model.joints[0].origin_quaternion,
                                   q_xyzw, atol=1e-15)
        np.testing.assert_allclose(q_model.joints[0].origin_position,
                                   [.1, .2, .3], atol=1e-15)
        T0 = forward_kinematics_3d([0.], q_model).end_effector_pose.to_transform_matrix()
        np.testing.assert_allclose(
            T0[:3, :3], quat_wxyz_matrix(0.8, -0.1, 0.2, 0.3),
            atol=1e-12, rtol=0)

    def test_world_base_includes_non_unit_base_transform(self):
        m = read_model(MJCF_MODEL, load_mjcf, "world", "tool")
        self.assertEqual(m.base_frame, "world")
        for q in ([0., 0.], [0.3, -0.05], [-0.8, 0.2]):
            with self.subTest(q=q):
                actual = forward_kinematics_3d(q, m).end_effector_pose.to_transform_matrix()
                np.testing.assert_allclose(actual, mjcf_oracle(np.asarray(q)),
                                           atol=1e-12, rtol=0)

    def test_radian_explicit_degree_and_axisangle(self):
        radian_xml = MJCF_MODEL.replace(
            "<worldbody>", '<compiler angle="radian" eulerseq="xyz"/><worldbody>')
        radian_xml = radian_xml.replace("range=\"-90 90\"", "range=\"-1.5 1.5\"")
        radian_xml = radian_xml.replace(
            f'euler="{MJCF_ARM_EULER[0]} {MJCF_ARM_EULER[1]} {MJCF_ARM_EULER[2]}"',
            'axisangle="1 2 3 0.6"')
        radian_xml = radian_xml.replace(
            f'euler="{MJCF_TOOL_EULER[0]} {MJCF_TOOL_EULER[1]} {MJCF_TOOL_EULER[2]}"',
            'quat="0.7 0.2 -0.3 0.4"')
        m = read_model(radian_xml, load_mjcf, "base", "tool")
        np.testing.assert_allclose(m.joint_lower, [-1.5, -0.2], atol=0)
        np.testing.assert_allclose(m.joint_upper, [1.5, 0.3], atol=0)
        T_arm = translate(MJCF_ARM_POS) @ transform(
            rotation=axis_rotation([1., 2., 3.], 0.6))
        T_tool = translate(MJCF_TOOL_POS) @ transform(
            rotation=quat_wxyz_matrix(0.7, 0.2, -0.3, 0.4))
        axis1 = np.asarray(MJCF_HINGE_AXIS) / np.linalg.norm(MJCF_HINGE_AXIS)
        axis2 = np.asarray(MJCF_SLIDE_AXIS) / np.linalg.norm(MJCF_SLIDE_AXIS)
        for q in ([0., 0.], [0.4, 0.1], [-1.0, -0.12]):
            with self.subTest(q=q):
                T_hinge = (T_arm @ translate(MJCF_HINGE_POS)
                           @ transform(rotation=axis_rotation(axis1, q[0]))
                           @ translate(-np.asarray(MJCF_HINGE_POS)))
                T_slider = translate(MJCF_SLIDER_POS) @ transform(
                    rotation=quat_wxyz_matrix(*MJCF_SLIDER_QUAT))
                T_slide = (T_slider @ translate(MJCF_SLIDE_POS)
                           @ translate(axis2 * q[1])
                           @ translate(-np.asarray(MJCF_SLIDE_POS)))
                expected = T_hinge @ T_slide @ T_tool
                actual = forward_kinematics_3d(q, m).end_effector_pose.to_transform_matrix()
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

        explicit_degree = MJCF_MODEL.replace(
            "<worldbody>", '<compiler angle="degree" autolimits="true"/><worldbody>')
        a = read_model(MJCF_MODEL, load_mjcf, "base", "tool")
        b = read_model(explicit_degree, load_mjcf, "base", "tool")
        np.testing.assert_allclose(a.joint_lower, b.joint_lower, atol=0)
        np.testing.assert_allclose(a.joint_upper, b.joint_upper, atol=0)
        for q in ([0.2, 0.05], [-1.0, -0.1]):
            np.testing.assert_allclose(
                forward_kinematics_3d(q, a).end_effector_pose.to_transform_matrix(),
                forward_kinematics_3d(q, b).end_effector_pose.to_transform_matrix(),
                atol=1e-14, rtol=0)

    def test_mjcf_jacobian_matches_central_difference(self):
        m = read_model(MJCF_MODEL, load_mjcf, "world", "tool")
        for q in ([0.2, 0.05], [-0.8, -0.1]):
            with self.subTest(q=q):
                J = compute_jacobian_6d(q, m)["jacobian"]
                Jfd = central_difference_transform(
                    lambda x: mjcf_oracle(np.asarray(x)), np.asarray(q), 1e-6)
                np.testing.assert_allclose(J, Jfd, atol=5e-9, rtol=0)

    def test_quaternion_sign_equivalence_in_error_metric(self):
        q = quat_wxyz_matrix(*MJCF_BASE_QUAT)
        q_xyzw = np.asarray(MJCF_BASE_QUAT, dtype=float)[[1, 2, 3, 0]]
        q_xyzw = q_xyzw / np.linalg.norm(q_xyzw)
        self.assertAlmostEqual(quat_angle(q_xyzw, q_xyzw), 0., places=12)
        self.assertAlmostEqual(quat_angle(q_xyzw, -q_xyzw), 0., places=12)
        self.assertAlmostEqual(rotation_angle(q, q), 0., places=12)

    def test_invalid_angle_setting_rejected(self):
        bad = MJCF_MODEL.replace("<worldbody>", '<compiler angle="grad"/><worldbody>')
        with self.assertRaises(ValidationError):
            read_model(bad, load_mjcf, "base", "tool")


if __name__ == "__main__":
    unittest.main()