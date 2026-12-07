"""三维 IK/Reachability Deadline 专项测试（确定性时钟，不依赖真实等待）。

覆盖：初始 seed FK 超时、候选 FK 超时、超时候选不得接受、几何预处理不计入预算、
局部/全局预算关系、有效解保留、双分支共享全局 deadline。
"""
import math
import unittest
from unittest.mock import patch

import numpy as np

from core import JointModel, Pose, RobotModel
from common.kinematics import check_reachability_3d, forward_kinematics_3d, inverse_kinematics_3d
from common.kinematics import core_3d

from .kinematics_3d_fixtures import m3


class ManualClock:
    def __init__(self, value=0.0):
        self.value = float(value)

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)


class ScheduledClock:
    def __init__(self, values):
        self.values = list(values)
        self.index = 0
        self.calls = []

    def __call__(self):
        value = self.values[self.index] if self.index < len(self.values) else self.values[-1]
        self.calls.append(value)
        self.index += 1
        return float(value)


def home_target(model):
    return forward_kinematics_3d(np.zeros(model.dof), model).end_effector_pose


def single_axis_model(length=1.0):
    model = RobotModel.create_serial_chain("one", [
        JointModel("j1", "revolute", [0, 0, 1], [0, 0, 0], [0, 0, 0, 1], -math.pi, math.pi)
    ])
    offset = np.eye(4)
    offset[0, 3] = length
    return RobotModel.create_serial_chain("one", model.joints, end_effector_offset=offset)


class TestDeadlineControl(unittest.TestCase):
    def test_01_initial_seed_fk_overruns_deadline(self):
        """初始 Seed FK 执行期间越过 deadline：不进入候选、记录中断。"""
        model = m3()
        clock = ManualClock(0.0)
        original = core_3d._fk_internal

        def slow_fk(q, robot_model):
            clock.advance(2.0)
            return original(q, robot_model)

        with patch("common.kinematics.core_3d._fk_internal", side_effect=slow_fk):
            result = inverse_kinematics_3d(
                home_target(model), model, timeout_s=1.0, random_starts=0,
                max_iterations=5, _clock=clock)
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["joint_positions"])
        self.assertIsNone(result["best_attempt_joint_positions"])
        self.assertIsNone(result["diagnostic_configuration"])
        self.assertEqual(result["seed_status_counts"].get("SEED_DEADLINE_INTERRUPTED"), 1)
        self.assertTrue(result["budget_exhausted"])

    def test_02_candidate_fk_overruns_deadline(self):
        """候选 FK 返回后已越过 deadline：候选不得进入 best_attempt/接受。"""
        model = m3()
        clock = ManualClock(0.0)
        original = core_3d._fk_internal
        calls = {"count": 0}

        def slow_candidate_fk(q, robot_model):
            calls["count"] += 1
            # 准确序列：初始 FK、初始 Jacobian FK、迭代 FK、迭代 Jacobian FK、候选 FK。
            if calls["count"] == 5:
                clock.advance(2.0)
            return original(q, robot_model)

        target = Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        with patch("common.kinematics.core_3d._fk_internal", side_effect=slow_candidate_fk):
            result = inverse_kinematics_3d(
                target, model, timeout_s=1.0, random_starts=0,
                max_iterations=5, _clock=clock)
        self.assertGreaterEqual(calls["count"], 5, "候选 FK 未被实际调用")
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["joint_positions"])
        # best_attempt 只能来自 deadline 前已确认的初始位形
        self.assertIsNotNone(result["best_attempt_joint_positions"])
        np.testing.assert_allclose(result["best_attempt_joint_positions"], np.zeros(model.dof))
        self.assertEqual(result["diagnostic_configuration"], "best_attempt")
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["seed_status_counts"].get("SEED_DEADLINE_INTERRUPTED"), 1)

    def test_03_post_fk_candidate_not_accepted(self):
        """候选 FK 若正常完成本可满足容差，但返回后超时仍不得 CONVERGED。"""
        model = single_axis_model()
        theta = 0.01
        target = Pose([math.cos(theta), math.sin(theta), 0], [0, 0, 0, 1], "base")
        # 先证明同一候选在无超时时会收敛。
        baseline = inverse_kinematics_3d(target, model, random_starts=0, max_iterations=1)
        self.assertEqual(baseline["status"], "CONVERGED")
        self.assertLessEqual(baseline["position_error_m"], 1e-3)

        clock = ManualClock(0.0)
        original = core_3d._fk_internal
        calls = {"count": 0}

        def slow_candidate(q, robot_model):
            calls["count"] += 1
            if calls["count"] == 5:  # 初始 FK、初始 J FK、迭代 FK、迭代 J FK、候选 FK
                clock.advance(5.0)
            return original(q, robot_model)

        with patch("common.kinematics.core_3d._fk_internal", side_effect=slow_candidate):
            result = inverse_kinematics_3d(
                target, model, timeout_s=1.0, random_starts=0,
                max_iterations=1, _clock=clock)
        self.assertGreaterEqual(calls["count"], 5, "候选 FK 未被实际调用")
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["joint_positions"])
        self.assertTrue(result["budget_exhausted"])
        # 超时候选不得覆盖 deadline 前已确认的初始尝试 [0]
        self.assertIsNotNone(result["best_attempt_joint_positions"])
        np.testing.assert_allclose(result["best_attempt_joint_positions"], [0.0])

    def test_04_geometric_preprocessing_not_in_budget(self):
        """几何预处理耗时不计入数值 IK 预算：计时在几何检查之后。"""
        model = m3()
        clock = ManualClock(0.0)
        original_bound = core_3d.geometric_bound_m

        def slow_bound(robot_model):
            clock.advance(100.0)
            return original_bound(robot_model)

        with patch("common.kinematics.core_3d.geometric_bound_m", side_effect=slow_bound):
            result = inverse_kinematics_3d(
                home_target(model), model, timeout_s=10.0, random_starts=0,
                max_iterations=5, _clock=clock)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertFalse(result["budget_exhausted"])

    def test_05_local_timeout_global_remains(self):
        """position 已启动数值求解后局部超时，full_pose 仍有全局预算并可成功。"""
        model = m3()
        target = Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base")
        clock = ManualClock(0.0)
        original = core_3d._fk_internal
        calls = {"count": 0}
        advanced = {"done": False}

        def slow_iteration_fk(q, robot_model):
            calls["count"] += 1
            # 第 3 次 FK 为 position 分支的外层迭代当前位形；seed 已启动。
            if calls["count"] == 3 and not advanced["done"]:
                clock.advance(3.0)
                advanced["done"] = True
            return original(q, robot_model)

        with patch("common.kinematics.core_3d._fk_internal", side_effect=slow_iteration_fk):
            result = check_reachability_3d(
                target, model, random_starts=0, max_iterations=50,
                timeout_s=10.0, position_timeout_s=2.0, _clock=clock)
        self.assertGreaterEqual(calls["count"], 3, "position 数值求解未实际启动")
        self.assertEqual(result["position_ik_status"], "TIMEOUT")
        self.assertEqual(result["position_ik_seed_status_counts"].get(
            "SEED_DEADLINE_INTERRUPTED"), 1)
        self.assertEqual(result["pose_ik_status"], "CONVERGED")
        self.assertTrue(result["pose_ik_attempted"])
        self.assertFalse(result["budget_exhausted"])

    def test_06_global_exhausted_full_not_started(self):
        """position 已启动数值求解并耗尽全局预算：full_pose 不得启动。"""
        model = m3()
        target = Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base")
        clock = ManualClock(0.0)
        original = core_3d._fk_internal
        calls = {"count": 0}
        advanced = {"done": False}

        def slow_iteration_fk(q, robot_model):
            calls["count"] += 1
            if calls["count"] == 3 and not advanced["done"]:
                clock.advance(3.0)
                advanced["done"] = True
            return original(q, robot_model)

        with patch("common.kinematics.core_3d._fk_internal", side_effect=slow_iteration_fk):
            result = check_reachability_3d(
                target, model, random_starts=0, max_iterations=50,
                timeout_s=2.0, position_timeout_s=5.0, _clock=clock)
        self.assertGreaterEqual(calls["count"], 3, "position 数值求解未实际启动")
        self.assertEqual(result["position_ik_status"], "TIMEOUT")
        self.assertEqual(result["position_ik_seed_status_counts"].get(
            "SEED_DEADLINE_INTERRUPTED"), 1)
        self.assertFalse(result["pose_ik_attempted"])
        self.assertIsNone(result["pose_ik_status"])
        self.assertIsNone(result["pose_reachable"])
        self.assertTrue(result["budget_exhausted"])

    def test_07_valid_solution_survives_later_timeout(self):
        """已经确认的有效解不会因后续超时降级为 TIMEOUT。"""
        model = m3()
        clock = ScheduledClock([0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
        result = inverse_kinematics_3d(
            home_target(model), model, random_starts=1, max_iterations=5,
            timeout_s=2.0, _clock=clock)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertIsNotNone(result["joint_positions"])
        self.assertTrue(result["budget_exhausted"])
        # Seed 间到期不是任何 Seed 的终态；只有已启动并收敛的 Home Seed。
        self.assertEqual(result["seed_status_counts"], {"SEED_CONVERGED": 1})
        self.assertEqual(sum(result["seed_status_counts"].values()), 1)

    def test_09_reachability_geometric_not_in_budget(self):
        """Reachability 的几何预处理耗时也不计入共享求解预算。"""
        model = m3()
        clock = ManualClock(0.0)
        original_bound = core_3d.geometric_bound_m

        def slow_bound(robot_model):
            clock.advance(100.0)
            return original_bound(robot_model)

        with patch("common.kinematics.core_3d.geometric_bound_m", side_effect=slow_bound):
            result = check_reachability_3d(
                home_target(model), model, random_starts=0, max_iterations=50,
                timeout_s=10.0, _clock=clock)
        self.assertEqual(result["position_ik_status"], "CONVERGED")
        self.assertEqual(result["pose_ik_status"], "CONVERGED")
        self.assertFalse(result["budget_exhausted"])

    def _initial_jacobian_timeout_case(self):
        model = m3()
        target = Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        clock = ManualClock(0.0)
        original = core_3d._geometric_jacobian
        calls = {"count": 0}
        advanced = {"done": False}

        def slow_initial_jacobian(q, robot_model):
            calls["count"] += 1
            if calls["count"] == 1 and not advanced["done"]:
                clock.advance(2.0)
                advanced["done"] = True
            return original(q, robot_model)

        with patch("common.kinematics.core_3d._geometric_jacobian",
                   side_effect=slow_initial_jacobian):
            result = inverse_kinematics_3d(
                target, model, timeout_s=1.0, random_starts=0,
                max_iterations=5, _clock=clock)
        return result, model, calls

    def test_10_initial_jacobian_deadline(self):
        """初始未收敛时，初始 Jacobian 计算期间耗尽 Deadline。"""
        result, model, calls = self._initial_jacobian_timeout_case()
        self.assertGreaterEqual(calls["count"], 1)
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertFalse(result["converged"])
        self.assertIsNone(result["joint_positions"])
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["seed_status_counts"].get("SEED_DEADLINE_INTERRUPTED"), 1)
        self.assertEqual(result["diagnostic_configuration"], "best_attempt")

    def test_11_no_dls_after_initial_jacobian_timeout(self):
        """初始 Jacobian 超时后不得启动 DLS。"""
        model = m3()
        target = Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        clock = ManualClock(0.0)
        original = core_3d._geometric_jacobian

        def slow_initial_jacobian(q, robot_model):
            clock.advance(2.0)
            return original(q, robot_model)

        with patch("common.kinematics.core_3d._geometric_jacobian",
                   side_effect=slow_initial_jacobian), \
                patch("common.kinematics.core_3d._dls_solve", wraps=core_3d._dls_solve) as dls:
            result = inverse_kinematics_3d(
                target, model, timeout_s=1.0, random_starts=0,
                max_iterations=5, _clock=clock)
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertEqual(dls.call_count, 0)

    def test_12_initial_best_attempt_retained_after_jacobian_timeout(self):
        """初始 best_attempt 在 Jacobian 超时后仍保留。"""
        result, model, _ = self._initial_jacobian_timeout_case()
        self.assertIsNotNone(result["best_attempt_joint_positions"])
        np.testing.assert_allclose(result["best_attempt_joint_positions"], np.zeros(model.dof))
        self.assertIsNotNone(result["best_attempt_position_error_m"])
        self.assertGreaterEqual(result["best_attempt_position_error_m"], 0.0)

    def test_13_converged_initial_skips_solve_jacobian(self):
        """初始 FK 已收敛时，求解阶段不再计算 Jacobian；诊断阶段只读计算一次。"""
        model = m3()
        target = home_target(model)
        with patch("common.kinematics.core_3d._geometric_jacobian",
                   wraps=core_3d._geometric_jacobian) as jac, \
                patch("common.kinematics.core_3d._dls_solve",
                      wraps=core_3d._dls_solve) as dls:
            result = inverse_kinematics_3d(
                target, model, random_starts=0, max_iterations=5)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertEqual(result["iterations"], 0)
        self.assertEqual(dls.call_count, 0)
        # 仅只读诊断需要一次 Jacobian；求解阶段不得提前计算。
        self.assertEqual(jac.call_count, 1)

    def test_14_diagnosis_cannot_revoke_confirmed_solution(self):
        """后续只读诊断耗时不得撤销已确认有效解。"""
        model = m3()
        target = home_target(model)
        clock = ManualClock(0.0)
        original = core_3d._diagnose

        def slow_diagnose(*args, **kwargs):
            clock.advance(100.0)
            return original(*args, **kwargs)

        with patch("common.kinematics.core_3d._diagnose", side_effect=slow_diagnose):
            result = inverse_kinematics_3d(
                target, model, timeout_s=1.0, random_starts=0,
                max_iterations=5, _clock=clock)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertTrue(result["converged"])
        self.assertIsNotNone(result["joint_positions"])
        self.assertFalse(result["budget_exhausted"])

    def test_15_later_seeds_not_started_after_global_budget(self):
        """已收敛后全局预算耗尽，后续 Seed 不得启动。"""
        model = m3()
        clock = ScheduledClock([0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
        result = inverse_kinematics_3d(
            home_target(model), model, random_starts=1, max_iterations=5,
            timeout_s=2.0, _clock=clock)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["seed_status_counts"], {"SEED_CONVERGED": 1})
        self.assertEqual(sum(result["seed_status_counts"].values()), 1)

    def test_16_converged_and_budget_exhausted_coexist(self):
        """budget_exhausted=true 与 CONVERGED 及有效解可同时存在。"""
        model = m3()
        clock = ScheduledClock([0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
        result = inverse_kinematics_3d(
            home_target(model), model, random_starts=1, max_iterations=5,
            timeout_s=2.0, _clock=clock)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertTrue(result["converged"])
        self.assertIsNotNone(result["joint_positions"])
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["seed_status_counts"], {"SEED_CONVERGED": 1})

    def test_08_branches_share_global_deadline(self):
        """Reachability 两分支共享同一个绝对全局 deadline，不重启预算。"""
        model = m3()
        target = Pose([0.3, 0.2, 0], [0, 0, 0, 1], "base")
        records = []
        original = core_3d._solve_ik_internal

        def recording(*args, **kwargs):
            records.append((kwargs.get("deadline"), kwargs.get("global_deadline")))
            return original(*args, **kwargs)

        clock = ManualClock(0.0)
        with patch("common.kinematics.core_3d._solve_ik_internal", side_effect=recording):
            check_reachability_3d(
                target, model, random_starts=0, max_iterations=50,
                timeout_s=10.0, position_timeout_s=5.0, _clock=clock)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0][1], 10.0)
        self.assertEqual(records[1][1], 10.0)
        self.assertEqual(records[0][0], 5.0)
        self.assertEqual(records[1][0], 10.0)


if __name__ == "__main__":
    unittest.main()
