"""V9.2 §6.1 三维可达性 / 双求解 / 截止测试。"""
import math
import unittest

import numpy as np

from core import JointModel, Pose, RobotModel
from common.kinematics import check_reachability_3d, forward_kinematics_3d, inverse_kinematics_3d

from .kinematics_3d_fixtures import joint, m3, spatial_3dof


class ScheduledClock:
    """按给定序列返回时间，耗尽后保持最后一个值。"""

    def __init__(self, values):
        self.values = list(values)
        self.index = 0

    def __call__(self):
        if self.index < len(self.values):
            value = self.values[self.index]
            self.index += 1
            return float(value)
        return float(self.values[-1])


def single_axis(length=1.0):
    model = RobotModel.create_serial_chain("one", [
        JointModel("j1", "revolute", [0, 0, 1], [0, 0, 0], [0, 0, 0, 1], -math.pi, math.pi)
    ])
    offset = np.eye(4)
    offset[0, 3] = length
    return RobotModel.create_serial_chain("one", model.joints, end_effector_offset=offset)


class TestReachability3D(unittest.TestCase):
    def test_07_frame_strict(self):
        """V9.2 test 7：Reachability 严格匹配 base_frame。"""
        model = m3()
        with self.assertRaises(Exception):
            check_reachability_3d(Pose([0.5, 0, 0], [0, 0, 0, 1], "world"), model)

    def test_13_dual_solve_semantics(self):
        """V9.2 test 13：position 与 full_pose 独立状态/证据。"""
        model = single_axis()
        target = Pose([1, 0, 0], [0, 0, 1, 0], "base")  # position 可达，90° 姿态不可达
        result = check_reachability_3d(target, model, random_starts=0, max_iterations=50)
        self.assertEqual(result["position_ik_status"], "CONVERGED")
        self.assertNotEqual(result["pose_ik_status"], "CONVERGED")
        self.assertTrue(result["position_reachable"])
        self.assertEqual(result["position_reachability_evidence"], "position_ik_solution")
        self.assertIsNone(result["pose_reachable"])
        self.assertEqual(result["pose_reachability_evidence"], "none")
        # 共享几何同时排除
        far = check_reachability_3d(Pose([2, 0, 0], [0, 0, 0, 1], "base"), model,
                                    random_starts=0)
        self.assertFalse(far["position_reachable"])
        self.assertFalse(far["pose_reachable"])
        self.assertEqual(far["position_reachability_evidence"], "position_workspace_upper_bound")
        self.assertEqual(far["pose_reachability_evidence"], "position_workspace_upper_bound")

    def test_35_local_timeout_then_full_pose(self):
        """V9.2 test 35：position 局部截止后 full_pose 仍可成功。"""
        model = m3()
        target = Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base")
        clock = ScheduledClock([0.0, 0.0, 0.0, 3.0])  # 第 3 次调用已越过局部截止 2s
        result = check_reachability_3d(
            target, model, random_starts=0, max_iterations=100,
            timeout_s=10.0, position_timeout_s=2.0, _clock=clock)
        self.assertEqual(result["position_ik_status"], "TIMEOUT")
        self.assertEqual(result["pose_ik_status"], "CONVERGED")
        self.assertTrue(result["position_reachable"])
        self.assertEqual(result["position_reachability_evidence"], "full_pose_ik_solution")
        self.assertTrue(result["pose_reachable"])
        self.assertEqual(result["pose_reachability_evidence"], "pose_ik_solution")
        self.assertFalse(result["budget_exhausted"])

    def test_36_global_deadline_prevents_start(self):
        """V9.2 test 36：全局截止阻止 full_pose 启动。"""
        model = m3()
        target = Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base")
        clock = ScheduledClock([0.0, 0.0, 0.0, 3.0])
        result = check_reachability_3d(
            target, model, random_starts=0, max_iterations=100,
            timeout_s=2.0, position_timeout_s=5.0, _clock=clock)
        self.assertEqual(result["position_ik_status"], "TIMEOUT")
        self.assertTrue(result["position_ik_attempted"])
        self.assertFalse(result["pose_ik_attempted"])
        self.assertIsNone(result["pose_ik_status"])
        self.assertEqual(result["pose_ik_seed_status_counts"], {})
        self.assertEqual(result["pose_reachability_evidence"], "none")
        self.assertIsNone(result["pose_reachable"])
        self.assertTrue(result["budget_exhausted"])

    def test_37_timeout_retains_solution(self):
        """V9.2 test 37：有效解跨截止保留，CONVERGED 与 budget_exhausted 共存。"""
        model = m3()
        target = forward_kinematics_3d(np.zeros(3), model).end_effector_pose
        clock = ScheduledClock([0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
        result = inverse_kinematics_3d(target, model, random_starts=1, max_iterations=10,
                                       timeout_s=2.0, _clock=clock)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertIsNotNone(result["joint_positions"])
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["seed_status_counts"], {"SEED_CONVERGED": 1})
        self.assertEqual(sum(result["seed_status_counts"].values()), 1)

    def test_47_geometric_tolerance_edge(self):
        """V9.2 test 47：B+tol/2 可初始收敛，B+2tol 才几何排除。"""
        model = single_axis(length=1.0)
        tolerance = 1e-3
        inside = inverse_kinematics_3d(
            Pose([1.0 + 0.5 * tolerance, 0, 0], [0, 0, 0, 1], "base"),
            model, random_starts=0, position_tolerance=tolerance)
        self.assertEqual(inside["status"], "CONVERGED")
        outside = inverse_kinematics_3d(
            Pose([1.0 + 2.0 * tolerance, 0, 0], [0, 0, 0, 1], "base"),
            model, random_starts=0, position_tolerance=tolerance)
        self.assertEqual(outside["status"], "GEOMETRICALLY_UNREACHABLE")

    def test_50_position_timeout_full_success(self):
        """V9.2 test 50：position 超时、full_pose 成功时位置证据由 full_pose 补足。"""
        model = m3()
        target = Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base")
        clock = ScheduledClock([0.0, 0.0, 0.0, 3.0])
        result = check_reachability_3d(
            target, model, random_starts=0, max_iterations=100,
            timeout_s=10.0, position_timeout_s=2.0, _clock=clock)
        self.assertEqual(result["position_ik_status"], "TIMEOUT")
        self.assertEqual(result["pose_ik_status"], "CONVERGED")
        self.assertTrue(result["position_reachable"])
        self.assertEqual(result["position_reachability_evidence"], "full_pose_ik_solution")
        self.assertTrue(result["pose_reachable"])
        self.assertEqual(result["pose_reachability_evidence"], "pose_ik_solution")
        self.assertIsNone(result["position_ik_joint_positions"])

    def test_51_position_success_full_failure(self):
        """V9.2 test 51：position 成功、full_pose 失败时位置证据仍为 true。"""
        model = single_axis()
        target = Pose([1, 0, 0], [0, 0, 1, 0], "base")
        result = check_reachability_3d(target, model, random_starts=0, max_iterations=50)
        self.assertEqual(result["position_ik_status"], "CONVERGED")
        self.assertNotEqual(result["pose_ik_status"], "CONVERGED")
        self.assertTrue(result["position_reachable"])
        self.assertEqual(result["position_reachability_evidence"], "position_ik_solution")
        self.assertIsNone(result["pose_reachable"])
        self.assertEqual(result["pose_reachability_evidence"], "none")


if __name__ == "__main__":
    unittest.main()
