"""Batch 1.3：数值容差与特征值降序一致性回归测试。"""
import copy
from itertools import product
import unittest

import numpy as np

from core import ExecutionStatus
from runtime import SkillContext, SkillExecutor, SkillRegistry
from skills.perception.geometry import EstimateObjectGeometryFromPointsSkill


def clone(value):
    return copy.deepcopy(value)


def box_points():
    return np.array(list(product([-1., 1.], [-1.5, 1.5], [-2., 2.]))) + [1., -2., .5]


def run_corrupt(corrupt):
    class FaultyGeometrySkill(EstimateObjectGeometryFromPointsSkill):
        def execute(self, inputs, context):
            result = dict(super().execute(inputs, context))
            corrupt(result)
            return result
    registry = SkillRegistry()
    registry.register(FaultyGeometrySkill())
    executor = SkillExecutor(registry, SkillContext())
    return executor.execute(FaultyGeometrySkill.build_metadata().skill_id,
                            dict(points=box_points(), frame_id="map"))


def random_rotation(rng):
    return np.linalg.qr(rng.normal(size=(3, 3)))[0]


class GeometryVerifyBatch13Tests(unittest.TestCase):
    def setUp(self):
        self.skill = EstimateObjectGeometryFromPointsSkill()
        self.valid = self.skill.kernel(points=box_points(), frame_id="map",
                                       ambiguity_ratio=.05, measurement_resolution_m=None)

    def assert_accepted(self, result):
        self.assertTrue(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.passed)
        self.assertTrue(verification.all_checks_passed(), verification.checks)

    def assert_rejected(self, result):
        self.assertFalse(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.passed)
        self.assertFalse(verification.all_checks_passed())
        self.assertFalse(verification.checks["geometry"])

    def test_acceptance_coplanar_three_points_pass(self):
        points = np.array([[0., 0., 0.], [1., 0., 1.], [0., 1., 1.]])
        result = self.skill.kernel(points=points, frame_id="map",
                                   ambiguity_ratio=.05, measurement_resolution_m=None)
        self.assertFalse(result["valid"])
        self.assertFalse(result["geometry_reliable"])
        self.assertEqual(result["failure_reason"], "rank_deficient")
        self.assertAlmostEqual(float(result["dimensions_m"][2]), 1.1102230246251565e-16,
                               places=30)
        self.assertAlmostEqual(float(result["rms_thickness_m"]), 1.1933953349202769e-16,
                               places=30)
        self.assert_accepted(result)
        outcome = SkillExecutor(
            self._registry_with_skill(), SkillContext()).execute(
                "perception.estimate_object_geometry_from_points",
                dict(points=points, frame_id="map"))
        self.assertEqual(outcome.status, ExecutionStatus.SUCCESS)
        self.assertFalse(outcome.outputs["valid"])
        self.assertTrue(outcome.verification.all_checks_passed())

    def _registry_with_skill(self):
        registry = SkillRegistry()
        registry.register(EstimateObjectGeometryFromPointsSkill())
        return registry

    def test_acceptance_1000_random_clouds_no_false_rejection(self):
        rng = np.random.default_rng(16)
        totals = {0.0: 0, 1e-12: 0, 1e-6: 0, 1.0: 0}
        valid_count = 0
        for z in (0.0, 1e-12, 1e-6, 1.0):
            for _ in range(250):
                x = rng.normal(size=(30, 3))
                x[:, 2] *= z
                x = x @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
                result = self.skill.kernel(points=x, frame_id="map",
                                           ambiguity_ratio=.05,
                                           measurement_resolution_m=None)
                self.assert_accepted(result)
                totals[z] += 1
                valid_count += int(result["valid"])
        self.assertEqual(totals, {0.0: 250, 1e-12: 250, 1e-6: 250, 1.0: 250})
        self.assertGreater(valid_count, 0)
        self.assertLess(valid_count, 1000)

    def test_scales_offsets_rotations_and_degenerate_clouds(self):
        rng = np.random.default_rng(321)
        offsets = (np.zeros(3), np.array([1e3, -2e3, 5e2]), np.array([1e6, -2e6, 5e5]))
        scales = (1e-3, 1.0, 1e3)
        for scale in scales:
            for offset in offsets:
                with self.subTest(scale=scale, offset=offset.tolist()):
                    R = random_rotation(rng)
                    # 正常三维云：不同尺度/偏移/随机旋转全部不得误拒。
                    full = rng.normal(size=(30, 3)) @ R.T * scale + offset
                    normal = self.skill.kernel(points=full, frame_id="map",
                                               ambiguity_ratio=.05,
                                               measurement_resolution_m=None)
                    self.assert_accepted(normal)
                    # 随机旋转后共面、共线、重合退化云：验证器接受正常退化结果。
                    plane = rng.normal(size=(30, 3))
                    plane[:, 2] = 0.
                    for base, reason, deg in (
                            (plane, "rank_deficient", "coplanar"),
                            (rng.normal(size=(30, 1)) *
                             (lambda d: d / np.linalg.norm(d))(rng.normal(size=3)),
                             "rank_deficient", "collinear"),
                            (np.tile(rng.normal(size=3), (10, 1)),
                             "rank_deficient", "coincident")):
                        pts = base @ random_rotation(rng).T * scale + offset
                        result = self.skill.kernel(points=pts, frame_id="map",
                                                   ambiguity_ratio=.05,
                                                   measurement_resolution_m=None)
                        self.assertFalse(result["valid"])
                        self.assertEqual(result["failure_reason"], reason)
                        self.assertEqual(result["degeneracy_type"], deg)
                        self.assert_accepted(result)

    def test_rms_anomaly_still_rejected(self):
        corrupted = dict(clone(self.valid), measurement_resolution_m=.01,
                         min_observable_thickness_m=.01, rms_thickness_m=100.,
                         thickness_observability="above_measurement_resolution")
        self.assert_rejected(corrupted)
        # 即使存在大坐标偏移，100 m 异常仍远大于按整体尺度推导的容差。
        shifted = self.skill.kernel(
            points=box_points() + np.array([1e6, -2e6, 5e5]), frame_id="map",
            ambiguity_ratio=.05, measurement_resolution_m=None)
        self.assert_accepted(shifted)
        bad_shift = dict(clone(shifted), measurement_resolution_m=.01,
                         min_observable_thickness_m=.01, rms_thickness_m=100.,
                         thickness_observability="above_measurement_resolution")
        self.assert_rejected(bad_shift)

    def _with_eigenvalues(self, eigenvalues, covariance=None):
        values = np.asarray(eigenvalues, dtype=float)
        result = clone(self.valid)
        result["eigenvalues_m2"] = values
        result["covariance_m2"] = (np.diag(values) if covariance is None
                                   else covariance)
        return result

    def test_eigenvalues_descending_order(self):
        base = self.valid
        self.assertEqual(base["eigenvalues_m2"].tolist(), [4., 2.25, 1.])
        # 完整逆序与相邻交换：协方差迹保持不变，仅排序错误。
        for label, values in (
                ("full reverse", [1., 2.25, 4.]),
                ("swap 0-1", [2.25, 4., 1.]),
                ("swap 1-2", [4., 1., 2.25])):
            with self.subTest(label=label):
                corrupted = dict(clone(base), eigenvalues_m2=np.array(values))
                self.assert_rejected(corrupted)
        # 相等、接近相等、零特征值、不同数量级：降序合法输出通过。
        for label, values in (
                ("equal", [2.25, 2.25, 2.25]),
                ("near equal descending", [2.0 + 1e-12, 2.0, 1.0]),
                ("zero eigenvalue", [2.0, 1.0, 0.0]),
                ("multi-order descending", [1e6, 1e2, 1e-6]),
                ("multi-order zero", [1e6, 1e-6, 0.0])):
            with self.subTest(label=label):
                self.assert_accepted(self._with_eigenvalues(values))
        # 接近相等但明显逆序、零特征值逆序、不同数量级相邻交换：拒绝。
        for label, values in (
                ("near equal reversed", [2.0, 2.0 + 1e-12, 1.0]),
                ("zero reversed", [1.0, 0.0, 2.0]),
                ("multi-order swap", [1e6, 1e-6, 1e2]),
                ("multi-order reversed", [1e-6, 1e2, 1e6])):
            with self.subTest(label=label):
                self.assert_rejected(self._with_eigenvalues(values))
        # 容差内（数量级上的双精度舍入）允许，容差外拒绝。
        self.assert_accepted(self._with_eigenvalues([2.0 + 1e-15, 2.0, 1.0]))
        # 实际正常退化协方差（共面）通过，逆序版本拒绝。
        plane = np.array([[x, y, .5] for x in np.linspace(-1, 1, 5)
                          for y in np.linspace(-1, 1, 5)])
        degenerate = self.skill.kernel(points=plane, frame_id="map",
                                       ambiguity_ratio=.05, measurement_resolution_m=None)
        self.assertFalse(degenerate["valid"])
        self.assert_accepted(degenerate)
        self.assert_rejected(dict(clone(degenerate),
                                  eigenvalues_m2=degenerate["eigenvalues_m2"][::-1].copy()))

    def test_reversed_eigenvalues_fail_full_executor_chain(self):
        result = run_corrupt(
            lambda r: r.update(eigenvalues_m2=r["eigenvalues_m2"][::-1].copy()))
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertTrue(result.verification.passed)
        self.assertFalse(result.verification.all_checks_passed())
        self.assertFalse(result.verification.checks["geometry"])
        self.assertIn("verify: failed", result.logs)


if __name__ == "__main__":
    unittest.main()