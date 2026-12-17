"""独立验收补充：几何输出协方差/特征值、尺寸/RMS 厚度及零厚度一致性测试。"""
import copy
from itertools import product
import math
import unittest

import numpy as np

from core import ExecutionStatus
from runtime import SkillContext, SkillExecutor, SkillRegistry
from skills.perception.geometry import EstimateObjectGeometryFromPointsSkill


def clone(value):
    return copy.deepcopy(value)


def box_points():
    return np.array(list(product([-1., 1.], [-1.5, 1.5], [-2., 2.]))) + [1., -2., .5]


def coplanar_points():
    return np.array([[x, y, .5] for x in np.linspace(-1, 1, 5)
                     for y in np.linspace(-1, 1, 5)])


def geometry_inputs(points=None, resolution=None):
    return dict(points=box_points() if points is None else points, frame_id="map",
                ambiguity_ratio=0.05, measurement_resolution_m=resolution)


def run_corrupt(inputs, corrupt):
    class FaultyGeometrySkill(EstimateObjectGeometryFromPointsSkill):
        def execute(self, inputs, context):
            result = dict(super().execute(inputs, context))
            corrupt(result)
            return result
    registry = SkillRegistry()
    registry.register(FaultyGeometrySkill())
    executor = SkillExecutor(registry, SkillContext())
    return executor.execute(FaultyGeometrySkill.build_metadata().skill_id, inputs)


class GeometryVerifyExtraConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.skill = EstimateObjectGeometryFromPointsSkill()
        self.valid = self.skill.kernel(**geometry_inputs())
        self.valid_res = self.skill.kernel(**geometry_inputs(resolution=1e-3))

    def assert_accepted(self, result):
        self.assertTrue(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.all_checks_passed(), verification.checks)

    def assert_rejected(self, result):
        self.assertFalse(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.passed)
        self.assertFalse(verification.all_checks_passed())
        self.assertFalse(verification.checks["geometry"])

    def assert_faulty_run_rejected(self, inputs, corrupt):
        result = run_corrupt(inputs, corrupt)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertTrue(result.verification.passed)
        self.assertFalse(result.verification.all_checks_passed())
        self.assertFalse(result.verification.checks["geometry"])
        self.assertIn("verify: failed", result.logs)
        return result

    def test_baseline_values_and_normal_outputs(self):
        self.assertEqual(self.valid["dimensions_m"].tolist(), [4., 3., 2.])
        self.assertEqual(self.valid["eigenvalues_m2"].tolist(), [4., 2.25, 1.])
        self.assertEqual(self.valid["rms_thickness_m"], 1.)
        self.assertEqual(self.valid["relative_thickness"], .5)
        self.assertTrue(self.valid["valid"])
        self.assert_accepted(self.valid)
        self.assert_accepted(self.valid_res)
        coplanar = self.skill.kernel(**geometry_inputs(coplanar_points()))
        self.assertFalse(coplanar["valid"])
        self.assert_accepted(coplanar)
        line = np.column_stack([np.linspace(-1, 1, 50), np.zeros(50), np.zeros(50)])
        line = line + np.random.default_rng(3).normal(0, 1e-9, line.shape)
        small = self.skill.kernel(**geometry_inputs(line))
        self.assertFalse(small["valid"])
        self.assert_accepted(small)

    def test_v1_zero_dimension_rejected_without_resolution(self):
        for dims in ([4., 3., 0.], [4., 0., 2.], [0., 3., 2.]):
            with self.subTest(dims=dims):
                corrupted = dict(clone(self.valid), dimensions_m=np.array(dims))
                self.assert_rejected(corrupted)
        self.assert_faulty_run_rejected(
            geometry_inputs(),
            lambda r: r.update(dimensions_m=np.array([4., 3., 0.])))

    def test_v2_rms_thickness_bound(self):
        observed = float(self.valid["dimensions_m"][2])
        half = observed / 2.
        self.assertAlmostEqual(self.valid["rms_thickness_m"], half)
        # 有分辨率时无交叉乘积约束，单独验证 Popoviciu 上界 RMS <= d/2。
        bad = dict(clone(self.valid),
                   measurement_resolution_m=.01, min_observable_thickness_m=.01,
                   rms_thickness_m=100.,
                   thickness_observability="above_measurement_resolution")
        self.assert_rejected(bad)
        for rms, expected in ((math.nextafter(half, 0.), True),
                              (half, True),
                              (half * (1. + 1e-10), True),
                              (half * (1. + 1e-8), False)):
            with self.subTest(rms=rms):
                r = dict(clone(self.valid),
                         measurement_resolution_m=.01, min_observable_thickness_m=.01,
                         rms_thickness_m=rms,
                         thickness_observability="above_measurement_resolution")
                if expected:
                    self.assert_accepted(r)
                else:
                    self.assert_rejected(r)
        self.assert_faulty_run_rejected(
            geometry_inputs(),
            lambda r: r.update(measurement_resolution_m=.01,
                               min_observable_thickness_m=.01,
                               rms_thickness_m=100.,
                               thickness_observability="above_measurement_resolution"))

    def test_v3_covariance_eigenvalue_trace_consistency(self):
        self.assertAlmostEqual(float(np.trace(self.valid["covariance_m2"])),
                               float(np.sum(self.valid["eigenvalues_m2"])))
        zero_eigs = dict(clone(self.valid), eigenvalues_m2=np.zeros(3))
        self.assert_rejected(zero_eigs)
        # 协方差被篡改而特征值不变，同样应被 trace 一致性拦截。
        changed_cov = clone(self.valid)
        changed_cov["covariance_m2"] = np.eye(3)
        self.assert_rejected(changed_cov)
        # 特征值形状/负值/非有限值。
        for bad in (np.zeros(2), np.array([4., -2.25, 1.]),
                    np.array([4., np.nan, 1.]), np.zeros((3, 1))):
            with self.subTest(eigs=bad):
                self.assert_rejected(dict(clone(self.valid), eigenvalues_m2=bad))
        for bad_cov in (np.zeros((2, 2)), np.eye(4),
                        np.array([[np.nan, 0, 0], [0, 1, 0], [0, 0, 1]])):
            with self.subTest(cov=bad_cov):
                self.assert_rejected(dict(clone(self.valid), covariance_m2=bad_cov))
        self.assert_faulty_run_rejected(
            geometry_inputs(),
            lambda r: r.update(eigenvalues_m2=np.zeros(3)))


if __name__ == "__main__":
    unittest.main()