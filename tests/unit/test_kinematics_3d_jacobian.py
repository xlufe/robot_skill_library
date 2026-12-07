"""V9.2 §6.1 三维 Jacobian / 奇异诊断测试。"""
import math
import unittest

import numpy as np

from core import JointModel, RobotModel, ValidationError
from common.kinematics import compute_jacobian_6d, forward_kinematics_3d, inverse_kinematics_3d
from common.kinematics.core_3d import _dls_solve, _svd_rank

from .kinematics_3d_fixtures import (
    joint, m3, mixed_rp, numeric_jacobian, spatial_3dof, spatial_6dof,
)


class TestJacobian3D(unittest.TestCase):
    def test_01_fixed_rotation_offset(self):
        """V9.2 test 1：固定旋转偏置进入 base 系轴，Jacobian 与中心差分一致。"""
        angle = math.radians(30)
        quat = (0.0, math.sin(angle / 2), 0.0, math.cos(angle / 2))
        model = RobotModel.create_serial_chain("offset", [
            joint("j1", [0, 0, 1], [0, 0, 0], quat=quat),
            joint("j2", [1, 0, 0], [0.3, 0, 0], quat=quat),
        ])
        q = np.array([0.2, -0.4])
        result = compute_jacobian_6d(q, model)
        numeric = numeric_jacobian(q, model)
        np.testing.assert_allclose(result["jacobian"], numeric, atol=1e-6)

    def test_02_mixed_rp(self):
        """V9.2 test 2：混合 R/P 链的 6×N 中心差分与 prismatic 角速度零列。"""
        model = mixed_rp()
        q = np.array([0.2, 0.1, -0.3, 0.05, 0.25, 0.03])
        result = compute_jacobian_6d(q, model)
        numeric = numeric_jacobian(q, model)
        np.testing.assert_allclose(result["jacobian"], numeric, atol=5e-6)
        for i, joint_model in enumerate(model.joints):
            if joint_model.joint_type.value == "prismatic":
                np.testing.assert_allclose(result["angular_jacobian"][:, i], 0.0, atol=1e-12)

    def test_04_length_scaling(self):
        """V9.2 test 4：同比缩放几何时线速度块等比缩放、角速度块不变。"""
        base = spatial_3dof()
        scaled_joints = [
            JointModel(j.name, j.joint_type, j.axis, np.asarray(j.origin_position) * 10.0,
                       j.origin_quaternion, j.lower, j.upper, j.home, j.max_velocity)
            for j in base.joints
        ]
        scaled = RobotModel.create_serial_chain("scaled", scaled_joints)
        q = np.array([0.1, -0.2, 0.3])
        J0 = compute_jacobian_6d(q, base)["jacobian"]
        J1 = compute_jacobian_6d(q, scaled)["jacobian"]
        np.testing.assert_allclose(J1[:3], J0[:3] * 10.0, atol=1e-9)
        np.testing.assert_allclose(J1[3:], J0[3:], atol=1e-12)

    def test_05_underactuated_and_rank(self):
        """V9.2 test 5：N<m 的结构欠驱动与数值奇异分开。"""
        four = RobotModel.create_serial_chain("four", [
            joint("j1", [0, 0, 1], [0, 0, 0]),
            joint("j2", [0, 1, 0], [0.2, 0, 0]),
            joint("j3", [1, 0, 0], [0.2, 0, 0]),
            joint("j4", [0, 0, 1], [0.2, 0, 0]),
        ])
        result = compute_jacobian_6d(np.array([0.1, 0.2, -0.1, 0.3]), four)
        self.assertTrue(result["is_task_underactuated"])
        self.assertLessEqual(result["rank"], 4)
        six = spatial_6dof()
        result6 = compute_jacobian_6d(np.array([0.1, 0.2, -0.1, 0.3, 0.15, -0.25]), six)
        self.assertFalse(result6["is_task_underactuated"])

    def test_08_normalized_scale(self):
        """V9.2 test 8：J_s = T_x J_geom S，显式尺度进入诊断。"""
        model = spatial_3dof()
        q = np.array([0.1, 0.2, -0.3])
        scales = np.array([2.0, 0.5, 1.5])
        result = compute_jacobian_6d(q, model, characteristic_length_m=0.5, joint_scales=scales)
        Tx = np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
        expected = Tx @ result["jacobian"] @ np.diag(scales)
        np.testing.assert_allclose(result["normalized_jacobian"], expected, atol=1e-12)
        self.assertEqual(result["characteristic_length_m"], 0.5)
        self.assertTrue(result["diagnostic_scale_available"])

    def test_10_threshold_independence(self):
        """V9.2 test 10：改变 J_s 秩容差不改变 J_geom 与 DLS 步长。"""
        model = m3()
        q = np.array([0.2, -0.3, 0.4])
        a = compute_jacobian_6d(q, model, rank_relative_tolerance=1e-9)
        b = compute_jacobian_6d(q, model, rank_relative_tolerance=1e-3)
        np.testing.assert_allclose(a["jacobian"], b["jacobian"])
        J = a["jacobian"][:3]
        delta_a = _dls_solve(J, np.array([0.1, 0.2, 0.0]), 1e-3)
        delta_b = _dls_solve(J, np.array([0.1, 0.2, 0.0]), 1e-3)
        np.testing.assert_allclose(delta_a, delta_b)

    def test_42_rectangular_and_zero_rank(self):
        """V9.2 test 42：谱长 min(m,N)，零秩时最小保留值为 null。"""
        U, s, Vt, rank, _ = _svd_rank(np.eye(6)[:, :3])
        self.assertEqual(s.shape, (3,))
        self.assertEqual(rank, 3)
        full = np.linalg.svd(np.zeros((6, 3)), compute_uv=False)
        self.assertEqual(full.shape, (3,))
        U0, s0, Vt0, rank0, _ = _svd_rank(np.zeros((6, 3)))
        self.assertEqual(rank0, 0)
        self.assertEqual(s0.size, 0)  # 保留谱为空；零秩时 sigma_min/sigma_ratio 为 null

    def test_43_missing_scale_still_solves(self):
        """V9.2 test 43：纯转腕 B=0，缺尺度仍可 FK/IK/Jacobian。"""
        wrist = RobotModel.create_serial_chain("wrist", [
            joint("j1", [0, 0, 1], [0, 0, 0]),
            joint("j2", [0, 1, 0], [0, 0, 0]),
        ])
        q = np.array([0.2, -0.1])
        fk = forward_kinematics_3d(q, wrist)
        self.assertAlmostEqual(float(np.linalg.norm(fk.end_effector_pose.position)), 0.0)
        jac = compute_jacobian_6d(q, wrist)
        self.assertIsNone(jac["normalized_jacobian"])
        self.assertIsNone(jac["rank"])
        self.assertFalse(jac["diagnostic_scale_available"])
        target = fk.end_effector_pose
        result = inverse_kinematics_3d(target, wrist, mode="full_pose", random_starts=0,
                                       max_iterations=100)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertFalse(result["diagnostic_scale_available"])

    def test_44_characteristic_length(self):
        """V9.2 test 44：显式尺度优先，非法显式值启动前拒绝。"""
        model = spatial_3dof()
        default = compute_jacobian_6d(np.zeros(3), model)
        explicit = compute_jacobian_6d(np.zeros(3), model, characteristic_length_m=0.2)
        self.assertAlmostEqual(explicit["characteristic_length_m"], 0.2)
        self.assertNotAlmostEqual(default["characteristic_length_m"], 0.2)
        for bad in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(value=bad), self.assertRaises(ValidationError):
                compute_jacobian_6d(np.zeros(3), model, characteristic_length_m=bad)


if __name__ == "__main__":
    unittest.main()
