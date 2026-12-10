"""V9.2 §6.1 三维 IK / 阻尼 / 候选 / 诊断测试。"""
import math
import unittest
from unittest.mock import patch

import numpy as np

from core import JointModel, RobotModel, ValidationError
from common.kinematics import inverse_kinematics_3d
from common.kinematics.core_3d import (
    _Candidate, _deduplicate, _dls_solve, _geometric_jacobian, _mode_jacobian,
    _mp_solve, _position_task_weights, _quaternion_error, _right_jacobian_inverse,
    _solve_ik_internal, _svd_rank, _weighted_system,
)

from .kinematics_3d_fixtures import (
    FakeClock, joint, m3, spatial_3dof, spatial_6dof,
)


def quat_axis(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.array([*(axis * math.sin(angle / 2)), math.cos(angle / 2)])


def solve(model, target, **overrides):
    params = dict(
        mode="position", position_tolerance=1e-3, orientation_tolerance=1e-3,
        max_iterations=100, damping=1e-3, random_starts=0, task_weights=None,
        joint_weights=None, joint_scales=None, seed_q=None, include_alternatives=False,
        max_solutions=3, large_rotation_correction=False, characteristic_length_m=None,
        deadline=None, global_deadline=None,
    )
    params.update(overrides)
    return _solve_ik_internal(target, model, **params)


def single_axis_model(zero_limits=False, length=1.0):
    lo = 0.0 if zero_limits else -math.pi
    hi = 0.0 if zero_limits else math.pi
    model = RobotModel.create_serial_chain("one", [
        JointModel("j1", "revolute", [0, 0, 1], [0, 0, 0], [0, 0, 0, 1], lo, hi)
    ])
    offset = np.eye(4)
    offset[0, 3] = length
    return RobotModel.create_serial_chain("one", model.joints, end_effector_offset=offset)


class TestIKMath(unittest.TestCase):
    def test_03_orientation_error_derivative(self):
        """V9.2 test 3：同一光滑分支 e_o 的有限差分与右雅可比逆一致。"""
        target = quat_axis([0, 0, 1], 0.5)
        current = np.array([0.0, 0.0, 0.0, 1.0])
        e_o = _quaternion_error(target, current)
        Jw = np.array([[0.0], [0.0], [1.0]])
        predicted = -_right_jacobian_inverse(e_o) @ Jw
        eps = 1e-6
        finite = (_quaternion_error(target, quat_axis([0, 0, 1], eps)) -
                  _quaternion_error(target, quat_axis([0, 0, 1], -eps))) / (2 * eps)
        np.testing.assert_allclose(finite, predicted[:, 0], atol=2e-6)
        # 四元数换号不改变误差
        np.testing.assert_allclose(_quaternion_error(-target, current), e_o, atol=1e-12)

    def test_09_correction_sign(self):
        """V9.2 test 9：修正步应降低 FK 姿态误差，反向步应增大。"""
        target = quat_axis([0, 0, 1], 0.1)
        e_o = _quaternion_error(target, np.array([0, 0, 0, 1.0]))
        Jw = np.array([[0.0], [0.0], [1.0]])
        Jw_eff = _right_jacobian_inverse(e_o) @ Jw
        delta = _dls_solve(Jw_eff, e_o, 1e-6)[0]
        self.assertGreater(delta, 0.0)
        forward = np.linalg.norm(_quaternion_error(target, quat_axis([0, 0, 1], delta)))
        backward = np.linalg.norm(_quaternion_error(target, quat_axis([0, 0, 1], -delta)))
        self.assertLess(forward, float(np.linalg.norm(e_o)))
        self.assertGreater(backward, forward)

    def test_11_weight_units(self):
        """V9.2 test 11：正对角向量与对角矩阵等价，非 SPD 拒绝。"""
        model = m3()
        J_ik = np.eye(3)
        e = np.array([0.1, -0.2, 0.05])
        w_vec = _weighted_system(J_ik, e, "position", model, 1e-3, 1e-3,
                                 np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]),
                                 np.ones(3))
        w_mat = _weighted_system(J_ik, e, "position", model, 1e-3, 1e-3,
                                 np.diag([1.0, 2.0, 3.0]), np.eye(3), np.ones(3))
        np.testing.assert_allclose(w_vec[0], w_mat[0])
        np.testing.assert_allclose(w_vec[3], w_mat[3])
        np.testing.assert_allclose(w_vec[4], w_mat[4])
        with self.assertRaises(ValidationError):
            spd = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            _weighted_system(J_ik, e, "position", model, 1e-3, 1e-3, spd, None, None)

    def test_12_weighted_mp_and_nullspace(self):
        """V9.2 test 12：λ=0 的 MP 任务投影与零空间。"""
        J = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        z = _mp_solve(J, np.array([2.0, 3.0]))
        np.testing.assert_allclose(z, [2.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(J @ z, [2.0, 0.0], atol=1e-12)
        U, s, Vt, rank, _ = _svd_rank(J)
        N_z = np.eye(3) - Vt[:rank, :].T @ Vt[:rank, :]
        np.testing.assert_allclose(J @ N_z, 0.0, atol=1e-12)

    def test_24_dual_solve_weights(self):
        """V9.2 test 24：Reachability 的 6 维权重分别取位置块与完整矩阵。"""
        np.testing.assert_allclose(_position_task_weights(np.arange(1.0, 7.0)), [1, 2, 3])
        np.testing.assert_allclose(_position_task_weights(np.diag(np.arange(1.0, 7.0))),
                                   np.diag([1, 2, 3]))
        model = m3()
        target = __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        from common.kinematics import check_reachability_3d
        weights = np.eye(6) + 0.1 * np.outer(np.arange(1.0, 7.0), np.arange(1.0, 7.0))
        result = check_reachability_3d(target, model, random_starts=2, max_iterations=50,
                                       task_weights=weights, joint_weights=np.eye(3))
        self.assertIn(result["position_ik_status"], ("CONVERGED", "TIMEOUT", "MAX_ITERATIONS",
                                                     "SINGULAR_STALL"))

    def test_28_zero_damping_mp(self):
        """V9.2 test 28：λ=0 走 SVD MP，正阻尼给出不同任务分量。"""
        J = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        b = np.array([2.0, 3.0])
        np.testing.assert_allclose(_dls_solve(J, b, 0.0), [2.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(_dls_solve(J, b, 1.0), [1.0, 0.0, 0.0], atol=1e-12)
        with self.assertRaises(ValidationError):
            inverse_kinematics_3d(__import__("core").Pose([1, 0, 0], [0, 0, 0, 1], "base"),
                                  m3(), damping=0.0)

    def test_29_truncated_mp(self):
        """V9.2 test 29：截断谱的 MP 使用有效矩阵。"""
        J = np.diag([1.0, 1e-10])
        z = _mp_solve(J, np.array([1.0, 1.0]))
        np.testing.assert_allclose(z, [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(J @ z, [1.0, 0.0], atol=1e-12)
        _, s, _, rank, _ = _svd_rank(J)
        self.assertEqual(rank, 1)
        self.assertEqual(s.shape, (1,))

    def test_30_raw_kernel(self):
        """V9.2 test 30：数值核方向在原矩阵仍有被舍弃的非零谱。"""
        J = np.diag([1.0, 1e-10])
        U, s, Vt = np.linalg.svd(J, full_matrices=False)
        N_z = np.eye(2) - Vt[:1, :].T @ Vt[:1, :]
        residual = float(np.linalg.norm(J @ N_z))
        self.assertGreater(residual, 0.0)
        self.assertAlmostEqual(residual, 1e-10, delta=1e-15)

    def test_31_target_solvability(self):
        """V9.2 test 31：满行秩与当前 b 可解性分开。"""
        J = np.diag([1.0, 0.0])
        U, s, Vt, rank, _ = _svd_rank(J)
        self.assertEqual(rank, 1)
        b_bad = np.array([0.0, 1.0])
        residual_bad = b_bad - U @ (U.T @ b_bad)
        self.assertGreater(float(np.linalg.norm(residual_bad)), 1e-9)
        b_ok = np.array([2.0, 0.0])
        residual_ok = b_ok - U @ (U.T @ b_ok)
        self.assertLessEqual(float(np.linalg.norm(residual_ok)), 1e-12)
        self.assertFalse(rank == 2)
        self.assertTrue(rank == 2 or float(np.linalg.norm(residual_ok)) <= 1e-9)

    def test_33_correction_block(self):
        """V9.2 test 33：修正块只替换角速度块并进入 J_ik。"""
        model = spatial_3dof()
        q = np.array([0.2, -0.3, 0.4])
        J_geom = _geometric_jacobian(q, model)
        e_o = np.array([0.0, 0.0, 0.5])
        J_plain, _, _ = _mode_jacobian("full_pose", J_geom, e_o, False)
        J_corrected, _, _ = _mode_jacobian("full_pose", J_geom, e_o, True)
        np.testing.assert_allclose(J_plain[:3], J_corrected[:3])
        np.testing.assert_allclose(J_corrected[3:], _right_jacobian_inverse(e_o) @ J_geom[3:])
        self.assertFalse(np.allclose(J_plain[3:], J_corrected[3:]))

    def test_34_exact_pi_fallback(self):
        """V9.2 test 34：精确 π 使用几何块与 α=1/2，无 NaN。"""
        model = single_axis_model()
        target = __import__("core").Pose([-1, 0, 0], [0, 0, 1, 0], "base")
        e_o = _quaternion_error(target.orientation, np.array([0, 0, 0, 1.0]))
        J_geom = _geometric_jacobian(np.zeros(1), model)
        J_ik, alpha, fallback = _mode_jacobian("full_pose", J_geom, e_o, True)
        self.assertEqual(alpha, 0.5)
        self.assertTrue(fallback)
        np.testing.assert_allclose(J_ik[3:], J_geom[3:])
        self.assertTrue(np.all(np.isfinite(J_ik)))
        result = inverse_kinematics_3d(target, model, mode="full_pose", random_starts=0,
                                       max_iterations=100, large_rotation_correction=True)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertLessEqual(result["position_error_m"], 1e-3)
        self.assertLessEqual(result["orientation_error_rad"], 1e-3)


class TestIKControl(unittest.TestCase):
    def test_14_solution_vs_attempt(self):
        """V9.2 test 14：仅 CONVERGED 提供 joint_positions，失败仍给 best_attempt。"""
        model = m3()
        good = inverse_kinematics_3d(__import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base"),
                                     model, random_starts=0)
        self.assertEqual(good["status"], "CONVERGED")
        self.assertIsNotNone(good["joint_positions"])
        self.assertIsNotNone(good["best_attempt_joint_positions"])
        locked = single_axis_model(zero_limits=True)
        bad = inverse_kinematics_3d(__import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base"),
                                    locked, random_starts=0, max_iterations=2)
        self.assertNotEqual(bad["status"], "CONVERGED")
        self.assertIsNone(bad["joint_positions"])
        self.assertIsNotNone(bad["best_attempt_joint_positions"])

    def test_15_seed_status_counts(self):
        """V9.2 test 15：计数只统计实际启动 seed，几何早退为 {}。"""
        model = m3()
        result = inverse_kinematics_3d(__import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base"),
                                       model, random_starts=4, max_iterations=100)
        self.assertGreaterEqual(sum(result["seed_status_counts"].values()), 1)
        self.assertLessEqual(sum(result["seed_status_counts"].values()), 5)
        geometric = inverse_kinematics_3d(
            __import__("core").Pose([2, 0, 0], [0, 0, 0, 1], "base"), model, random_starts=4)
        self.assertEqual(geometric["seed_status_counts"], {})

    def test_16_damping_cap(self):
        """V9.2 test 16：λ=λ_max 被拒后当前 seed 立即停滞。"""
        model = single_axis_model(zero_limits=True)
        target = __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        with patch("common.kinematics.core_3d._dls_solve", wraps=_dls_solve) as mocked:
            result = solve(model, target, max_iterations=1, damping=1e3, max_damping_attempts=3)
        self.assertLessEqual(mocked.call_count, 1)
        self.assertEqual(result["seed_status_counts"].get("SEED_STALL"), 1)
        self.assertEqual(result["stall_reason"], "joint_limit")

    def test_25_iteration_and_deadline(self):
        """V9.2 test 25：max_iterations 边界、初始收敛与截止中断。"""
        model = m3()
        target = __import__("core").Pose([1, 0, 0], [0, 0, 0, 1], "base")
        with self.assertRaises(ValidationError):
            inverse_kinematics_3d(target, model, max_iterations=0)
        result = inverse_kinematics_3d(target, model, max_iterations=1, random_starts=0)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertEqual(result["iterations"], 0)

        class StepClock:
            def __init__(self):
                self.value = 0.0

            def __call__(self):
                value = self.value
                self.value += 2.0
                return value

        timed = inverse_kinematics_3d(target, model, timeout_s=1.0, random_starts=0,
                                      _clock=StepClock())
        self.assertEqual(timed["status"], "TIMEOUT")
        self.assertTrue(timed["budget_exhausted"])
        self.assertEqual(timed["seed_status_counts"], {})
        self.assertIsNone(timed["diagnostic_configuration"])

    def test_26_damping_recompute(self):
        """V9.2 test 26：提高 λ 必须重算步长。"""
        J = np.array([[1.0]])
        b = np.array([1.0])
        low = _dls_solve(J, b, 0.1)
        high = _dls_solve(J, b, 1.0)
        np.testing.assert_allclose(low, [1.0 / 1.01], atol=1e-12)
        np.testing.assert_allclose(high, [1.0 / 2.0], atol=1e-12)
        self.assertFalse(np.allclose(low, high))

    def test_27_seed_damping_isolation(self):
        """V9.2 test 27：新 seed 从初始 damping 重新开始，不继承上一 seed 终值。"""
        model = single_axis_model(zero_limits=True)
        target = __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        seen = []

        def recording(J, b, damping):
            seen.append(float(damping))
            return _dls_solve(J, b, damping)

        with patch("common.kinematics.core_3d._dls_solve", side_effect=recording):
            result = solve(model, target, max_iterations=1, damping=0.1,
                           max_damping_attempts=2, seed_q=np.zeros(1))
        self.assertTrue(seen)
        self.assertEqual(seen[0], 0.1)
        self.assertIn("SEED_STALL", result["seed_status_counts"])

    def test_final_damping_is_step_lambda(self):
        """final_damping 必须记录生成该试步的 λ，而不是接受后衰减的 λ。"""
        from common.kinematics import forward_kinematics_3d
        model = spatial_3dof()
        target = forward_kinematics_3d(
            np.array([0.3, -0.2, 0.1]), model).end_effector_pose
        seen = []

        def recording(J, b, damping):
            seen.append(float(damping))
            return _dls_solve(J, b, damping)

        with patch("common.kinematics.core_3d._dls_solve", side_effect=recording):
            result = inverse_kinematics_3d(
                target, model, mode="position", random_starts=0, max_iterations=50)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertGreater(result["iterations"], 0)
        self.assertTrue(seen)
        self.assertAlmostEqual(result["final_damping"], seen[-1], places=15)

    def test_32_underactuated_initial(self):
        """V9.2 test 32：欠驱动初始满足目标，b=0 时 full_row_rank=false、exact=true。"""
        model = spatial_3dof()
        from common.kinematics import forward_kinematics_3d
        target = forward_kinematics_3d(np.zeros(3), model).end_effector_pose
        result = inverse_kinematics_3d(target, model, mode="full_pose", random_starts=0,
                                       max_iterations=2)
        self.assertEqual(result["status"], "CONVERGED")
        self.assertEqual(result["iterations"], 0)
        self.assertFalse(result["primary_task_full_row_rank"])
        self.assertTrue(result["primary_task_exact"])

    def test_38_diagnostic_selection(self):
        """V9.2 test 38：solution / best_attempt 各自重算诊断。"""
        model = m3()
        target = __import__("core").Pose([1, 0, 0], [0, 0, 0, 1], "base")
        solution = inverse_kinematics_3d(target, model, random_starts=0)
        self.assertEqual(solution["diagnostic_configuration"], "solution")
        self.assertIsNotNone(solution["rank_z"])
        locked = single_axis_model(zero_limits=True)
        failure = inverse_kinematics_3d(
            __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base"),
            locked, random_starts=0, max_iterations=2)
        self.assertEqual(failure["diagnostic_configuration"], "best_attempt")
        self.assertIsNotNone(failure["rank_z"])

    def test_39_nullable_without_configuration(self):
        """V9.2 test 39：几何早退/无评估超时的诊断字段为 null。"""
        model = m3()
        geometric = inverse_kinematics_3d(
            __import__("core").Pose([2, 0, 0], [0, 0, 0, 1], "base"), model, random_starts=0)
        for key in ("diagnostic_configuration", "diagnostic_scale_available", "final_damping",
                    "condition_number", "singular_at_solution", "primary_task_full_row_rank",
                    "primary_task_exact", "least_squares_projection_preserved",
                    "null_space_dimension", "rank_z", "sigma_min_z", "sigma_ratio_z",
                    "near_singular", "joint_positions", "best_attempt_joint_positions"):
            self.assertIsNone(geometric[key], key)
        self.assertFalse(geometric["redundancy_optimized"])

    def test_40_dedup_and_order(self):
        """V9.2 test 40：按 C/seed/迭代/评估顺序排序并合并近邻解。"""
        candidates = [
            _Candidate(np.array([0.0, 0.0]), 2.0, 0, 1, 1, 0.1, 0.0, 0.0),
            _Candidate(np.array([1e-7, 0.0]), 1.0, 0, 1, 2, 0.1, 0.0, 0.0),
            _Candidate(np.array([1.0, 0.0]), 3.0, 1, 1, 3, 0.1, 0.0, 0.0),
        ]
        kept = _deduplicate(candidates, np.ones(2))
        self.assertEqual(len(kept), 2)
        np.testing.assert_allclose(kept[0].q, [1e-7, 0.0])
        np.testing.assert_allclose(kept[1].q, [1.0, 0.0])
        mixed = [
            _Candidate(np.array([0.0, 0.0]), 1.0, 0, 0, 1, 0.1, 0.0, 0.0),
            _Candidate(np.array([4e-7, 0.0]), 2.0, 0, 0, 2, 0.1, 0.0, 0.0),
        ]
        self.assertEqual(len(_deduplicate(mixed, np.array([2.0, 0.1]))), 1)

    def test_41_alternatives(self):
        """V9.2 test 41：alternatives 不含最佳解，按上限截取。"""
        model = m3()
        target = __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        off = inverse_kinematics_3d(target, model, random_starts=4, max_iterations=100,
                                    include_alternatives=False, max_solutions=3)
        self.assertGreater(off["candidate_count"], 1)
        self.assertEqual(off["alternatives"], [])
        on = inverse_kinematics_3d(target, model, random_starts=4, max_iterations=100,
                                   include_alternatives=True, max_solutions=1)
        self.assertLessEqual(len(on["alternatives"]), 1)
        self.assertEqual(on["candidate_count"], off["candidate_count"])
        if on["alternatives"]:
            self.assertFalse(np.allclose(on["alternatives"][0]["joint_positions"],
                                         on["joint_positions"]))

    def test_45_status_enum(self):
        """V9.2 test 45：正常结果只使用五态，不出现旧兜底枚举。"""
        model = m3()
        statuses = set()
        statuses.add(inverse_kinematics_3d(
            __import__("core").Pose([1, 0, 0], [0, 0, 0, 1], "base"), model,
            random_starts=0)["status"])
        statuses.add(inverse_kinematics_3d(
            __import__("core").Pose([2, 0, 0], [0, 0, 0, 1], "base"), model,
            random_starts=0)["status"])
        locked = single_axis_model(zero_limits=True)
        statuses.add(inverse_kinematics_3d(
            __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base"), locked,
            random_starts=0, max_iterations=2)["status"])
        self.assertTrue(statuses.issubset({"CONVERGED", "GEOMETRICALLY_UNREACHABLE",
                                           "TIMEOUT", "MAX_ITERATIONS", "SINGULAR_STALL"}))
        self.assertNotIn("NO_SOLUTION_FOUND", statuses)
        from core.exceptions import ExecutionError
        self.assertEqual(ExecutionError.error_code, "INTERNAL_ERROR")
        # Metadata 的状态枚举不包含已删除的旧兜底名称
        from examples._setup import build_system
        registry, _, _, _ = build_system()
        semantics = registry.get("common.kinematics.inverse_kinematics_3d").metadata.output_semantics
        self.assertNotIn("NO_SOLUTION_FOUND", semantics["status"])

    def test_46_retry_cap(self):
        """V9.2 test 46：内部次数上限包含首次尝试；夹具可用更小上限。"""
        model = single_axis_model(zero_limits=True)
        target = __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        with patch("common.kinematics.core_3d._dls_solve", wraps=_dls_solve) as mocked:
            result = solve(model, target, max_iterations=1, damping=1e-3,
                           max_damping_attempts=2)
        self.assertLessEqual(mocked.call_count, 2)
        self.assertEqual(result["seed_status_counts"].get("SEED_STALL"), 1)

    def test_48_include_alternatives_false(self):
        """V9.2 test 48：关闭开关时即使多解也返回空列表。"""
        model = m3()
        target = __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        result = inverse_kinematics_3d(target, model, random_starts=4, max_iterations=100,
                                       include_alternatives=False, max_solutions=3)
        self.assertGreater(result["candidate_count"], 1)
        self.assertEqual(result["alternatives"], [])

    def test_49_include_alternatives_true(self):
        """V9.2 test 49：开启时数量不超过 max_solutions，最佳解不进入列表。"""
        model = m3()
        target = __import__("core").Pose([0.5, 0.5, 0], [0, 0, 0, 1], "base")
        for limit in (1, 3):
            with self.subTest(limit=limit):
                result = inverse_kinematics_3d(target, model, random_starts=4,
                                               max_iterations=100, include_alternatives=True,
                                               max_solutions=limit)
                self.assertLessEqual(len(result["alternatives"]), limit)
                self.assertGreaterEqual(result["candidate_count"], 1 + len(result["alternatives"]))
                for alternative in result["alternatives"]:
                    self.assertFalse(np.allclose(alternative["joint_positions"],
                                                 result["joint_positions"]))


if __name__ == "__main__":
    unittest.main()
