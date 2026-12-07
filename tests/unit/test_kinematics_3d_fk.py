"""V9.2 §6.1 三维 FK / 模型 / 限位 / codec 测试。"""
import math
import unittest
from dataclasses import replace

import numpy as np

from core import JointModel, JointType, Pose, RobotModel, ValidationError
from common.kinematics import check_joint_limits, forward_kinematics_3d
from robot_skill_mcp.codec import decode, encode

from .kinematics_3d_fixtures import (
    joint, m3, mixed_rp, redundant_7dof, spatial_3dof, spatial_6dof, fk_oracle,
)


class TestFK3D(unittest.TestCase):
    def test_01_fixed_rotation_offset(self):
        """V9.2 test 1：关节零位系固定旋转必须进入 base 系轴与 FK。"""
        angle = math.radians(30)
        q = (0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2))  # 绕 y 30°
        model = RobotModel.create_serial_chain("offset", [
            joint("j1", [0, 0, 1], [0, 0, 0], quat=q),
            joint("j2", [1, 0, 0], [0.3, 0, 0], quat=q),
        ])
        value = np.array([0.2, -0.4])
        result = forward_kinematics_3d(value, model)
        pose, origins, axes = fk_oracle(value, model)
        np.testing.assert_allclose(result.end_effector_pose.position, pose.position, atol=1e-12)
        np.testing.assert_allclose(result.end_effector_pose.orientation, pose.orientation, atol=1e-12)
        np.testing.assert_allclose(result.joint_origins_base, origins, atol=1e-12)
        np.testing.assert_allclose(result.joint_axes_base, axes, atol=1e-12)
        # 若错误地省略 origin 旋转，轴不会是 y 旋转后的方向
        self.assertFalse(np.allclose(result.joint_axes_base[1], [0, 0, 1]))

    def test_06_model_authority_and_conflicts(self):
        """V9.2 test 6：joints 是权威源，冲突字段明确拒绝。"""
        joints = spatial_3dof().joints
        model = RobotModel.create_serial_chain("chain", joints)
        np.testing.assert_allclose(model.joint_lower, [j.lower for j in joints])
        np.testing.assert_allclose(model.home_configuration, [j.home for j in joints])
        self.assertEqual(model.joint_names, tuple(j.name for j in joints))
        with self.assertRaises(ValidationError):
            RobotModel(
                name="bad", dof=3, joint_names=tuple(j.name for j in joints),
                joint_lower=[0.0, 0.0, 0.0], joint_upper=[1.0, 1.0, 1.0],
                home_configuration=[0.0, 0.0, 0.0], link_lengths=np.array([]),
                kinematics_type="serial_chain", joints=joints,
            )
        with self.assertRaises(ValidationError):
            RobotModel(
                name="bad", dof=3, joint_names=("a", "b", "c"),
                joint_lower=[0.0] * 3, joint_upper=[1.0] * 3,
                home_configuration=[0.0] * 3, link_lengths=[0.3, 0.2, 0.1],
                kinematics_type="serial_chain", joints=joints,
            )
        RobotModel.create_planar_arm(link_lengths=[0.3, 0.2], joint_lower=[0, 0])
        with self.assertRaises(ValidationError):
            RobotModel(
                name="mix", dof=2, joint_names=("a", "b"),
                joint_lower=[0, 0], joint_upper=[1, 1], home_configuration=[0, 0],
                link_lengths=[0.3, 0.2], joints=joints[:2],
            )
        # 保留 dataclasses.replace 兼容性
        copied = replace(model, capabilities=model.capabilities)
        self.assertEqual(copied.dof, model.dof)
        np.testing.assert_allclose(copied.joint_lower, model.joint_lower)

    def test_07_frame_strict(self):
        """V9.2 test 7：输出 frame 使用 base_frame，不做 world/base 别名。"""
        model = RobotModel.create_serial_chain(
            "named", m3().joints, base_frame="robot_base", end_effector_frame="tool")
        result = forward_kinematics_3d([0, 0, 0], model)
        self.assertEqual(result.end_effector_pose.frame_id, "robot_base")
        from common.kinematics.core_3d import validate_target_pose
        with self.assertRaises(ValidationError):
            validate_target_pose(Pose([1, 0, 0], [0, 0, 0, 1], "world"), model)

    def test_19_fk_analytic_values(self):
        """V9.2 test 19：M3 零位与已知位形的解析值。"""
        model = m3()
        zero = forward_kinematics_3d([0, 0, 0], model)
        np.testing.assert_allclose(zero.end_effector_pose.position, [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(zero.end_effector_pose.orientation, [0, 0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(zero.joint_origins_base, [[0, 0, 0], [0.5, 0, 0], [1, 0, 0]], atol=1e-12)
        q = np.array([0.2, -0.3, 0.4])
        result = forward_kinematics_3d(q, model)
        pose, origins, axes = fk_oracle(q, model)
        np.testing.assert_allclose(result.end_effector_pose.position, pose.position, atol=1e-12)
        np.testing.assert_allclose(result.end_effector_pose.orientation, pose.orientation, atol=1e-12)
        np.testing.assert_allclose(result.joint_origins_base, origins, atol=1e-12)
        np.testing.assert_allclose(result.joint_axes_base, axes, atol=1e-12)

    def test_20_3_6_7_dof(self):
        """V9.2 test 20：3/6/7 DOF 全链路 FK 维度与解析 oracle。"""
        for model in (spatial_3dof(), spatial_6dof(), redundant_7dof(), mixed_rp()):
            with self.subTest(model=model.name):
                q = np.linspace(-0.2, 0.25, model.dof)
                result = forward_kinematics_3d(q, model)
                pose, origins, axes = fk_oracle(q, model)
                self.assertEqual(result.joint_origins_base.shape, (model.dof, 3))
                self.assertEqual(result.joint_axes_base.shape, (model.dof, 3))
                np.testing.assert_allclose(result.end_effector_pose.position, pose.position, atol=1e-10)
                np.testing.assert_allclose(result.joint_origins_base, origins, atol=1e-10)
                np.testing.assert_allclose(result.joint_axes_base, axes, atol=1e-10)

    def test_21_joint_limits(self):
        """V9.2 test 21：planar/serial、revolute/prismatic 限位与容差。"""
        planar = RobotModel.create_planar_arm()
        within, clipped = check_joint_limits([0.1, 4.0, -4.0], planar, tolerance=1e-9)
        self.assertFalse(within)
        np.testing.assert_allclose(clipped, [0.1, math.pi, -math.pi])
        model = mixed_rp()
        q = np.array([0.0, 0.30, 0.0, -0.01, 0.0, 0.01])
        within, clipped = check_joint_limits(q, model, tolerance=1e-12)
        self.assertFalse(within)
        np.testing.assert_allclose(clipped[1], 0.25)
        np.testing.assert_allclose(clipped[3], 0.0)
        np.testing.assert_allclose(clipped[5], 0.01)

    def test_22_mcp_roundtrip(self):
        """V9.2 test 22：RobotModel/JointModel encode/decode 往返与 V5 兼容。"""
        model = spatial_3dof()
        payload = encode(model)
        self.assertEqual(payload["$type"], "RobotModel")
        self.assertEqual(payload["kinematics_type"], "serial_chain")
        self.assertEqual(payload["joints"][0]["$type"], "JointModel")
        decoded = decode(payload, "RobotModel")
        self.assertIsInstance(decoded, RobotModel)
        self.assertEqual(decoded.joint_names, model.joint_names)
        np.testing.assert_allclose(decoded.end_effector_offset, model.end_effector_offset)
        self.assertEqual(encode(decoded), payload)
        # V5 旧 planar payload 缺少新字段仍可解码
        planar_payload = encode(RobotModel.create_planar_arm())
        for key in ("joints", "base_frame", "end_effector_frame", "end_effector_offset"):
            planar_payload.pop(key, None)
        legacy = decode(planar_payload, "RobotModel")
        self.assertEqual(legacy.kinematics_type, "planar_revolute")
        self.assertEqual(legacy.base_frame, "base")
        # serial_chain 缺 joints 明确拒绝
        serial_payload = encode(model)
        serial_payload.pop("joints")
        with self.assertRaises(ValidationError):
            decode(serial_payload, "RobotModel")

    def test_17_readonly_arrays(self):
        """V9.2 test 17：内部与派生数组只读，外部输入不回写。"""
        model = spatial_3dof()
        with self.assertRaises(ValueError):
            model.joint_lower[0] = 9.0
        with self.assertRaises(ValueError):
            model.joints[0].axis[0] = 9.0
        internal = object.__getattribute__(model, "_joint_lower")
        with self.assertRaises(ValueError):
            internal[0] = 9.0
        with self.assertRaises(ValueError):
            internal.flags.writeable = True
        original = np.array([0.3, 0.2])
        planar = RobotModel.create_planar_arm(link_lengths=original)
        original[0] = 9.0
        np.testing.assert_allclose(planar.link_lengths, [0.3, 0.2])

    def test_52_immutability_four_paths(self):
        """V9.2 test 52：直接写、重新开启 writeable、属性副本、构造输入均不改内部。"""
        model = spatial_3dof()
        before = np.array(model.joint_lower, copy=True)
        # 1) 直接写入内部数组
        internal = object.__getattribute__(model, "_joint_lower")
        with self.assertRaises(ValueError):
            internal[0] = 99.0
        # 2) 重新开启 writeable（内部只读 base 视图）
        with self.assertRaises(ValueError):
            internal.flags.writeable = True
        # 3) 修改属性返回值（只读副本；先解冻副本）
        view = model.joint_lower
        view.flags.writeable = True
        view[0] = 77.0
        # 4) 修改原始构造输入数组
        raw = np.array([0.5, 0.6, 0.7])
        planar = RobotModel.create_planar_arm(link_lengths=raw)
        raw[0] = 9.0
        np.testing.assert_allclose(model.joint_lower, before)
        np.testing.assert_allclose(planar.link_lengths, [0.5, 0.6, 0.7])
        joints = [joint("j1", [0, 0, 1], [0, 0, 0]), joint("j2", [0, 1, 0], [0.2, 0, 0])]
        built = RobotModel.create_serial_chain("immutable", joints)
        np.testing.assert_allclose(built.joint_lower, [j.lower for j in joints])
        # 序列化保持顺序与数值
        decoded = decode(encode(model), "RobotModel")
        np.testing.assert_allclose(decoded.joint_lower, before)
        self.assertEqual(decoded.joint_names, model.joint_names)


if __name__ == "__main__":
    unittest.main()
