"""Batch 1.2 verify 内部一致性单元测试。

只调用声明输出字段进行一致性验证，不重新执行 PCA/RANSAC 核心算法。
覆盖独立验收 4 个反例、正常有效/退化结果、阈值边界、计数/索引不变量与
合法失败原因和非法诊断组合；异常输出通过 SkillExecutor 完整链必须得到
verification_failed，而正常算法返回的几何无效必须保持 status=success。
"""
import copy
from itertools import product
import unittest

import numpy as np

from core import ExecutionStatus
from runtime import SkillContext, SkillExecutor, SkillRegistry
from skills.perception.geometry import (
    EstimateObjectGeometryFromPointsSkill, SegmentPlaneSkill,
)


def clone(value):
    return copy.deepcopy(value)


def plane_inputs_ok():
    return dict(points=np.array([[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]]),
                frame_id="base", distance_threshold_m=1e-3, iterations=128, seed=0)


def plane_inputs_with_outlier():
    return dict(points=np.array([[0., 0., 1.], [0., 1., 1.], [1., 0., 1.],
                                 [1., 1., 1.], [0., 0., 5.]]),
                frame_id="base", distance_threshold_m=1e-3, iterations=128, seed=0)


def box_points():
    return np.array(list(product([-1., 1.], [-1.5, 1.5], [-2., 2.]))) + [1., -2., .5]


def slab_points():
    return np.array([[u, v, z]
                     for u in np.linspace(-.5, .5, 7)
                     for v in np.linspace(-.5, .5, 7)
                     for z in (-.0005, .0005)])


def geometry_inputs(points=None, resolution=None):
    return dict(points=box_points() if points is None else points, frame_id="map",
                ambiguity_ratio=0.05, measurement_resolution_m=resolution)


def run_executor(skill_cls, inputs, corrupt=None):
    if corrupt is None:
        skill = skill_cls()
    else:
        class FaultySkill(skill_cls):
            def execute(self, inputs, context):
                result = dict(super().execute(inputs, context))
                corrupt(result)
                return result
        skill = FaultySkill()
    registry = SkillRegistry()
    registry.register(skill)
    executor = SkillExecutor(registry, SkillContext())
    return executor.execute(skill.metadata.skill_id, inputs)


class SegmentPlaneVerifyConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.skill = SegmentPlaneSkill()
        self.valid = self.skill.kernel(**plane_inputs_ok())
        self.with_outlier = self.skill.kernel(**plane_inputs_with_outlier())

    def assert_accepted(self, result):
        self.assertTrue(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.passed)
        self.assertTrue(verification.all_checks_passed(), verification.checks)
        self.assertTrue(verification.checks["geometry"])

    def assert_rejected(self, result):
        self.assertFalse(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.passed)
        self.assertFalse(verification.all_checks_passed())
        self.assertFalse(verification.checks["geometry"])

    def assert_faulty_run(self, inputs, corrupt, expected_status=ExecutionStatus.VERIFICATION_FAILED):
        result = run_executor(SegmentPlaneSkill, inputs, corrupt)
        self.assertEqual(result.status, expected_status)
        self.assertTrue(result.verification.passed)
        self.assertFalse(result.verification.all_checks_passed())
        self.assertFalse(result.verification.checks["geometry"])
        self.assertIn("verify: failed", result.logs)
        return result

    def test_normal_valid_outputs_accepted(self):
        duplicated = self.skill.kernel(
            points=np.vstack([plane_inputs_with_outlier()["points"],
                              plane_inputs_with_outlier()["points"][:2]]),
            frame_id="base", distance_threshold_m=1e-3, iterations=128, seed=0)
        for result in (self.valid, self.with_outlier, duplicated):
            self.assert_accepted(result)
        outcome = run_executor(SegmentPlaneSkill, plane_inputs_ok())
        self.assertEqual(outcome.status, ExecutionStatus.SUCCESS)
        self.assertTrue(outcome.outputs["valid"])
        self.assertTrue(outcome.verification.all_checks_passed())

    def test_normal_degenerate_outputs_accepted(self):
        actual_cases = [
            (np.empty((0, 3)), "insufficient_points", "fewer_than_three_points"),
            (np.array([[0., 0., 0.]]), "insufficient_points", "fewer_than_three_points"),
            (np.array([[0., 0., 0.], [1., 0., 0.]]), "insufficient_points",
             "fewer_than_three_points"),
            (np.zeros((4, 3)), "duplicate_points", "all_points_coincident"),
            (np.array([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.], [1., 0., 0.]]),
             "duplicate_points", "insufficient_unique_points"),
            (np.arange(15).reshape(5, 3), "collinear_points", "all_unique_points_collinear"),
        ]
        for points, reason, detail in actual_cases:
            with self.subTest(reason=reason, detail=detail, n=len(points)):
                result = self.skill.kernel(points=points, frame_id="base",
                                           distance_threshold_m=1e-3, iterations=128, seed=0)
                self.assertFalse(result["valid"])
                self.assertEqual(result["failure_reason"], reason)
                self.assertEqual(result["failure_detail"], detail)
                self.assert_accepted(result)
                outcome = run_executor(SegmentPlaneSkill, dict(
                    points=points, frame_id="base", distance_threshold_m=1e-3))
                self.assertEqual(outcome.status, ExecutionStatus.SUCCESS)
                self.assertFalse(outcome.outputs["valid"])
                self.assertTrue(outcome.verification.all_checks_passed())
        # 合法失败契约的其它枚举（真实内核可产生的 no_consensus / degenerate_consensus 形态）
        for reason, detail, samples in (
                ("no_consensus", "no_non_degenerate_sample", 1),
                ("degenerate_consensus", "inliers_collinear", 0),
                ("degenerate_consensus", "final_unique_inliers_collinear", 0)):
            with self.subTest(reason=reason, detail=detail):
                synthetic = dict(
                    valid=False, failure_reason=reason, failure_detail=detail,
                    frame_id="base", plane=None, normal=None,
                    inlier_indices=np.empty(0, dtype=int),
                    outlier_indices=np.arange(3), rms_m=None,
                    unique_point_count=3, duplicate_point_count=0,
                    degenerate_sample_count=samples)
                self.assert_accepted(synthetic)

    def test_acceptance_counterexample_valid_with_failure_reason_rejected(self):
        for reason in ("no_consensus", "duplicate_points", "rank_deficient"):
            with self.subTest(reason=reason):
                corrupted = dict(clone(self.valid), failure_reason=reason)
                self.assert_rejected(corrupted)
        corrupted = dict(clone(self.valid), failure_detail="all_points_coincident")
        self.assert_rejected(corrupted)
        result = self.assert_faulty_run(
            plane_inputs_ok(), lambda r: r.update(failure_reason="no_consensus"))
        self.assertEqual(result.outputs["valid"], True)

    def test_acceptance_counterexample_two_points_unique_99_rejected(self):
        two_points = self.skill.kernel(
            points=np.array([[0., 0., 0.], [1., 0., 0.]]), frame_id="base",
            distance_threshold_m=1e-3, iterations=128, seed=0)
        corrupted = dict(clone(two_points), unique_point_count=99)
        self.assert_rejected(corrupted)
        self.assert_faulty_run(
            dict(points=np.array([[0., 0., 0.], [1., 0., 0.]]), frame_id="base",
                 distance_threshold_m=1e-3),
            lambda r: r.update(unique_point_count=99))

    def test_counts_and_index_integrity(self):
        bad_cases = []
        for key in ("unique_point_count", "duplicate_point_count"):
            for bad in (-1, True, 1.0, "3"):
                bad_cases.append((f"{key}={bad!r}", {key: bad}))
            bad_cases.append((f"{key}+1", {key: int(self.with_outlier[key]) + 1}))
        for bad in (-1, True, 1.0):
            bad_cases.append((f"degenerate_sample_count={bad!r}",
                              {"degenerate_sample_count": bad}))
        n = len(self.with_outlier["outlier_indices"]) + len(self.with_outlier["inlier_indices"])
        bad_cases.extend([
            ("plane None", {"plane": None}),
            ("normal None", {"normal": None}),
            ("rms negative", {"rms_m": -1.}),
            ("rms nan", {"rms_m": float("nan")}),
            ("rms None", {"rms_m": None}),
            ("plane shape", {"plane": np.zeros(3)}),
            ("normal shape", {"normal": np.zeros(2)}),
            ("normal non-unit", {"normal": np.array([0., 0., 2.])}),
            ("plane mismatch", {"plane": np.array([0., 1., 0., -1.])}),
            ("inlier float dtype", {"inlier_indices": self.with_outlier["inlier_indices"].astype(float)}),
            ("outlier overlap", {"outlier_indices": np.array([0], dtype=int)}),
            ("outlier missing", {"outlier_indices": np.empty(0, dtype=int)}),
            ("outlier duplicate", {"outlier_indices": np.array([4, 4], dtype=int)}),
            ("outlier unsorted", {"outlier_indices": np.array([2, 0, 1, 3, 4], dtype=int)}),
            ("inlier list type", {"inlier_indices": self.with_outlier["inlier_indices"].tolist()}),
        ])
        self.assertEqual(n, 5)
        for label, patch in bad_cases:
            with self.subTest(label=label):
                corrupted = dict(clone(self.with_outlier), **patch)
                self.assert_rejected(corrupted)

    def test_failure_contract_and_illegal_combinations(self):
        two_points = self.skill.kernel(
            points=np.array([[0., 0., 0.], [1., 0., 0.]]), frame_id="base",
            distance_threshold_m=1e-3, iterations=128, seed=0)
        coincident = self.skill.kernel(points=np.zeros((4, 3)), frame_id="base",
                                       distance_threshold_m=1e-3, iterations=128, seed=0)
        collinear = self.skill.kernel(points=np.arange(15).reshape(5, 3), frame_id="base",
                                      distance_threshold_m=1e-3, iterations=128, seed=0)
        for result in (two_points, coincident, collinear):
            self.assert_accepted(result)
        illegal = [
            ("insufficient plane", dict(clone(two_points), plane=np.zeros(4))),
            ("insufficient normal", dict(clone(two_points), normal=np.zeros(3))),
            ("insufficient rms", dict(clone(two_points), rms_m=0.0)),
            ("insufficient inlier", dict(clone(two_points), inlier_indices=np.array([0]))),
            ("insufficient outlier", dict(clone(two_points), outlier_indices=np.array([0, 2]))),
            ("unknown reason", dict(clone(two_points), failure_reason="other")),
            ("detail mismatch", dict(clone(two_points),
                                     failure_detail="all_points_coincident")),
            ("insufficient unique zero", dict(clone(two_points), unique_point_count=0,
                                              duplicate_point_count=2)),
            ("insufficient unique too big", dict(clone(two_points), unique_point_count=3,
                                                 duplicate_point_count=-1)),
            ("insufficient unique gt total", dict(clone(two_points), unique_point_count=3,
                                                  duplicate_point_count=0)),
            ("insufficient degenerate sample", dict(clone(two_points),
                                                    degenerate_sample_count=1)),
            ("duplicate unique mismatch", dict(clone(coincident), unique_point_count=2,
                                              duplicate_point_count=2)),
            ("duplicate total lt 3", dict(clone(two_points),
                                          failure_reason="duplicate_points",
                                          failure_detail="all_points_coincident",
                                          unique_point_count=1, duplicate_point_count=1)),
            ("collinear unique lt 3", dict(clone(collinear), unique_point_count=2,
                                          duplicate_point_count=3)),
            ("collinear degenerate sample", dict(clone(collinear),
                                                 degenerate_sample_count=1)),
            ("valid false with geometry", dict(clone(self.valid), valid=False)),
            ("invalid true", dict(clone(two_points), valid=True)),
            ("invalid detail empty", dict(clone(two_points), failure_detail="")),
        ]
        for label, corrupted in illegal:
            with self.subTest(label=label):
                self.assert_rejected(corrupted)


class EstimateGeometryVerifyConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.skill = EstimateObjectGeometryFromPointsSkill()
        self.valid = self.skill.kernel(**geometry_inputs())
        self.valid_res = self.skill.kernel(**geometry_inputs(resolution=1e-3))
        self.slab_res = self.skill.kernel(**geometry_inputs(slab_points(), resolution=1e-4))

    def assert_accepted(self, result):
        self.assertTrue(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.passed)
        self.assertTrue(verification.all_checks_passed(), verification.checks)
        self.assertTrue(verification.checks["geometry"])

    def assert_rejected(self, result):
        self.assertFalse(self.skill.check(result))
        verification = self.skill.verify(result)
        self.assertTrue(verification.passed)
        self.assertFalse(verification.all_checks_passed())
        self.assertFalse(verification.checks["geometry"])

    def assert_faulty_run(self, inputs, corrupt):
        result = run_executor(EstimateObjectGeometryFromPointsSkill, inputs, corrupt)
        self.assertEqual(result.status, ExecutionStatus.VERIFICATION_FAILED)
        self.assertTrue(result.verification.passed)
        self.assertFalse(result.verification.all_checks_passed())
        self.assertFalse(result.verification.checks["geometry"])
        self.assertIn("verify: failed", result.logs)
        return result

    def test_normal_valid_outputs_accepted(self):
        self.assert_accepted(self.valid)
        self.assert_accepted(self.valid_res)
        self.assertTrue(self.valid["valid"])
        self.assertTrue(self.valid_res["valid"])
        for inputs in (geometry_inputs(), geometry_inputs(resolution=1e-3)):
            outcome = run_executor(EstimateObjectGeometryFromPointsSkill, inputs)
            self.assertEqual(outcome.status, ExecutionStatus.SUCCESS)
            self.assertTrue(outcome.outputs["valid"])
            self.assertTrue(outcome.verification.all_checks_passed())

    def test_normal_degenerate_outputs_accepted(self):
        rng = np.random.default_rng(1234)
        xy = rng.uniform(-1, 1, (400, 2))
        line = np.column_stack([np.linspace(-1, 1, 100), np.zeros(100), np.zeros(100)])
        cases = [
            (np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]), None, "rank_deficient"),
            (np.column_stack([xy, np.full(len(xy), .5)]), None, "rank_deficient"),
            (np.column_stack([xy, .5 + rng.normal(0, 1e-9, len(xy))]), None,
             "thickness_below_numerical_floor"),
            (line + rng.normal(0, 1e-9, line.shape), None, "thickness_below_numerical_floor"),
            (np.tile([1.5, -2., .3], (10, 1)), None, "rank_deficient"),
            (slab_points(), 1e-2, "thickness_below_measurement_resolution"),
        ]
        for points, resolution, reason in cases:
            with self.subTest(reason=reason, n=len(points)):
                result = self.skill.kernel(**geometry_inputs(points, resolution))
                self.assertFalse(result["valid"])
                self.assertEqual(result["failure_reason"], reason)
                self.assert_accepted(result)
        for points, resolution in ((np.column_stack([xy, np.full(len(xy), .5)]), None),
                                   (slab_points(), 1e-2)):
            outcome = run_executor(EstimateObjectGeometryFromPointsSkill,
                                   geometry_inputs(points, resolution))
            self.assertEqual(outcome.status, ExecutionStatus.SUCCESS)
            self.assertFalse(outcome.outputs["valid"])
            self.assertTrue(outcome.verification.all_checks_passed())

    def test_acceptance_counterexample_relative_thickness_zero_rejected(self):
        corrupted = dict(clone(self.valid), relative_thickness=0.0)
        self.assert_rejected(corrupted)
        self.assert_faulty_run(geometry_inputs(),
                               lambda r: r.update(relative_thickness=0.0))

    def test_acceptance_counterexample_resolution_gt_thickness_rejected(self):
        observed = float(self.valid["dimensions_m"][2])
        bad_res = observed + 1.0
        corrupted = dict(clone(self.valid), measurement_resolution_m=bad_res,
                         min_observable_thickness_m=bad_res)
        self.assert_rejected(corrupted)
        corrupted["thickness_observability"] = "above_measurement_resolution"
        self.assert_rejected(corrupted)

        def mutate(r):
            res = float(r["dimensions_m"][2]) + 1.0
            r["measurement_resolution_m"] = res
            r["min_observable_thickness_m"] = res
        self.assert_faulty_run(geometry_inputs(), mutate)

    def test_numerical_floor_boundaries(self):
        floor = float(self.valid["relative_thickness_floor"])
        rms = float(self.valid["rms_thickness_m"])

        def with_relative(value):
            r = clone(self.valid)
            r["relative_thickness"] = float(value)
            r["min_observable_thickness_m"] = rms * floor / float(value)
            return r

        lower = np.nextafter(floor, 0.)
        higher = np.nextafter(floor, np.inf)
        for value in (lower, floor):
            with self.subTest(boundary=value, side="invalid"):
                r = with_relative(value)
                r.update(valid=False, geometry_reliable=False,
                         degeneracy_type="coplanar", failure_reason="thickness_below_numerical_floor",
                         thickness_observability="below_numerical_floor")
                self.assert_accepted(r)
                inconsistent = clone(r)
                inconsistent.update(valid=True, geometry_reliable=True,
                                    degeneracy_type="none", failure_reason="",
                                    thickness_observability="above_numerical_floor")
                self.assert_rejected(inconsistent)
        with self.subTest(boundary=higher, side="valid"):
            r = with_relative(higher)
            self.assertTrue(r["relative_thickness"] > r["relative_thickness_floor"])
            self.assert_accepted(r)
            inconsistent = clone(r)
            inconsistent.update(valid=False, geometry_reliable=False,
                                degeneracy_type="coplanar",
                                failure_reason="thickness_below_numerical_floor",
                                thickness_observability="below_numerical_floor")
            self.assert_rejected(inconsistent)

    def test_measurement_resolution_boundaries(self):
        observed = float(self.slab_res["dimensions_m"][2])
        self.assertTrue(self.slab_res["valid"])
        lower = np.nextafter(observed, 0.)
        higher = np.nextafter(observed, np.inf)
        for resolution in (observed, higher):
            with self.subTest(resolution=resolution, side="invalid"):
                r = clone(self.slab_res)
                r.update(measurement_resolution_m=float(resolution),
                         min_observable_thickness_m=float(resolution),
                         valid=False, geometry_reliable=False,
                         degeneracy_type="coplanar",
                         failure_reason="thickness_below_measurement_resolution",
                         thickness_observability="below_measurement_resolution")
                self.assert_accepted(r)
                inconsistent = clone(r)
                inconsistent.update(valid=True, geometry_reliable=True,
                                    degeneracy_type="none", failure_reason="",
                                    thickness_observability="above_measurement_resolution")
                self.assert_rejected(inconsistent)
        with self.subTest(resolution=lower, side="valid"):
            r = clone(self.slab_res)
            r.update(measurement_resolution_m=float(lower),
                     min_observable_thickness_m=float(lower))
            self.assertTrue(r["dimensions_m"][2] > lower)
            self.assert_accepted(r)
            inconsistent = clone(r)
            inconsistent.update(valid=False, geometry_reliable=False,
                                degeneracy_type="coplanar",
                                failure_reason="thickness_below_measurement_resolution",
                                thickness_observability="below_measurement_resolution")
            self.assert_rejected(inconsistent)

    def test_field_consistency_mutations(self):
        res = 1e-3
        cases = []
        cases.extend([
            ("rank mismatch", {"rank": 2}, self.valid),
            ("numerical rank >3", {"numerical_rank": 4, "rank": 4}, self.valid),
            ("effective mismatch", {"effective_rank": 2}, self.valid),
            ("independent zero", {"independent_point_count": 0}, self.valid),
            ("independent bool", {"independent_point_count": True}, self.valid),
            ("independent float", {"independent_point_count": 8.0}, self.valid),
            ("rank bool", {"rank": True, "numerical_rank": True}, self.valid),
            ("relative negative", {"relative_thickness": -0.1}, self.valid),
            ("relative >1", {"relative_thickness": 1.1}, self.valid),
            ("relative nan", {"relative_thickness": float("nan")}, self.valid),
            ("floor zero", {"relative_thickness_floor": 0.0}, self.valid),
            ("floor negative", {"relative_thickness_floor": -1e-8}, self.valid),
            ("floor 1", {"relative_thickness_floor": 1.0}, self.valid),
            ("rms negative", {"rms_thickness_m": -1.0}, self.valid),
            ("rms nan", {"rms_thickness_m": float("nan")}, self.valid),
            ("rms zero", {"rms_thickness_m": 0.0}, self.valid),
            ("min observable negative", {"min_observable_thickness_m": -1.0}, self.valid),
            ("min observable cross mismatch", {"min_observable_thickness_m": 123.0}, self.valid),
            ("dims shape", {"dimensions_m": np.zeros(2)}, self.valid),
            ("dims negative", {"dimensions_m": np.array([4., 3., -1.])}, self.valid),
            ("dims nan", {"dimensions_m": np.array([4., 3., float("nan")])}, self.valid),
            ("rotation zeros", {"rotation_matrix": np.zeros((3, 3))}, self.valid),
            ("quaternion zeros", {"quaternion_xyzw": np.zeros(4)}, self.valid),
            ("quaternion mismatch", {"quaternion_xyzw": np.array([0., 0., 0., 1.])}, self.valid),
            ("valid int", {"valid": 1}, self.valid),
            ("reliable bool", {"geometry_reliable": 1}, self.valid),
            ("reliable mismatch", {"geometry_reliable": False}, self.valid),
            ("orientation ambiguous false", {"orientation_ambiguous": False}, self.valid),
            ("valid failure reason", {"failure_reason": "rank_deficient"}, self.valid),
            ("valid degeneracy", {"degeneracy_type": "coplanar"}, self.valid),
            ("valid observability", {"thickness_observability": "below_numerical_floor"},
             self.valid),
            ("resolution zero", {"measurement_resolution_m": 0.0}, self.valid),
            ("resolution negative", {"measurement_resolution_m": -1.0}, self.valid),
            ("resolution nan", {"measurement_resolution_m": float("nan")}, self.valid),
            ("resolution string", {"measurement_resolution_m": "0.1"}, self.valid),
            ("resolution min obs mismatch", {"measurement_resolution_m": res,
                                             "min_observable_thickness_m": res * 2},
             self.valid_res),
            ("res valid obs numerical", {"thickness_observability": "above_numerical_floor"},
             self.valid_res),
            ("no res valid obs measurement",
             {"thickness_observability": "above_measurement_resolution"}, self.valid),
            ("res min obs mismatch", {"min_observable_thickness_m": res * 2}, self.valid_res),
            ("no res min obs mismatch", {"min_observable_thickness_m": 999.0}, self.valid),
            ("unknown reason", {"failure_reason": "other"}, self.valid),
            ("unknown degeneracy", {"degeneracy_type": "other"}, self.valid),
            ("unknown observability", {"thickness_observability": "other"}, self.valid),
            ("valid effective rank2", {"effective_rank": 2, "numerical_rank": 2, "rank": 2},
             self.valid),
            ("valid rel <= floor", {"relative_thickness": self.valid["relative_thickness_floor"]},
             self.valid),
        ])
        for label, patch, base in cases:
            with self.subTest(label=label):
                self.assert_rejected(dict(clone(base), **patch))

    def test_illegal_invalid_combinations_rejected_and_legal_priority_accepted(self):
        # 正常 coplanar 输出（effective_rank=2, rank_deficient）。
        coplanar = self.skill.kernel(
            **geometry_inputs(np.column_stack([
                np.random.default_rng(1).uniform(-1, 1, (30, 2)),
                np.zeros(30)])))
        self.assert_accepted(coplanar)
        for label, patch in (
                ("rank deficient wrong degeneracy", {"degeneracy_type": "collinear"}),
                ("rank deficient wrong observability",
                 {"thickness_observability": "above_numerical_floor"}),
                ("rank deficient empty reason", {"failure_reason": ""}),
                ("rank deficient valid", {"valid": True, "geometry_reliable": True}),
        ):
            with self.subTest(label=label):
                self.assert_rejected(dict(clone(coplanar), **patch))

        # 从 valid 输出构造数值底噪失败，但 rel 仍大于 floor（应拒绝）。
        bad_numeric = clone(self.valid)
        bad_numeric.update(valid=False, geometry_reliable=False, degeneracy_type="coplanar",
                           failure_reason="thickness_below_numerical_floor",
                           thickness_observability="below_numerical_floor")
        self.assert_rejected(bad_numeric)
        bad_numeric["degeneracy_type"] = "none"
        self.assert_rejected(bad_numeric)
        bad_numeric["degeneracy_type"] = "coincident"
        self.assert_rejected(bad_numeric)

        # 分辨率失败契约：必须提供分辨率、rel>floor、observed<=res，退化类型按 dims 优先级。
        for label, patch in (
                ("resolution failure no resolution",
                 {"failure_reason": "thickness_below_measurement_resolution",
                  "degeneracy_type": "coplanar",
                  "thickness_observability": "below_measurement_resolution",
                  "valid": False, "geometry_reliable": False}),
                ("resolution failure rel<=floor",
                 {"measurement_resolution_m": 2.5, "min_observable_thickness_m": 2.5,
                  "relative_thickness": self.valid["relative_thickness_floor"],
                  "failure_reason": "thickness_below_measurement_resolution",
                  "degeneracy_type": "coplanar",
                  "thickness_observability": "below_measurement_resolution",
                  "valid": False, "geometry_reliable": False}),
        ):
            with self.subTest(label=label):
                self.assert_rejected(dict(clone(self.valid), **patch))
        for resolution, expected_deg in ((2.5, "coplanar"), (3.5, "collinear"),
                                         (4.5, "coincident")):
            with self.subTest(resolution=resolution, degeneracy=expected_deg):
                r = clone(self.valid)
                r.update(measurement_resolution_m=resolution,
                         min_observable_thickness_m=resolution,
                         valid=False, geometry_reliable=False,
                         degeneracy_type=expected_deg,
                         failure_reason="thickness_below_measurement_resolution",
                         thickness_observability="below_measurement_resolution")
                self.assert_accepted(r)
                for wrong in ("coplanar", "collinear", "coincident"):
                    if wrong != expected_deg:
                        self.assert_rejected(dict(clone(r), degeneracy_type=wrong))
                self.assert_rejected(dict(clone(r), thickness_observability="above_numerical_floor"))

    def test_check_handles_malformed_outputs_without_raising(self):
        for value in ({}, {"valid": True}):
            self.assertFalse(self.skill.check(value))


if __name__ == "__main__":
    unittest.main()