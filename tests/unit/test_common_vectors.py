"""Common 数学技能（向量归一化 / 点变换 / 线段插值）契约测试。

每个技能覆盖正常路径、数值边界与形状/有限性异常；所有执行都走
``SkillExecutor``，从而同时验证输入契约、失败归一（``error_type``）与
``verify`` 后置条件。metadata 的 Agent 契约字段（units / output_semantics /
scope / unsupported_conditions / success_criteria / parameter_specs）也在这里
做回归断言。
"""
import unittest

import numpy as np

from common.mathematics import (
    InterpolateSegmentSkill, NormalizeVectorSkill, TransformPointsSkill,
)
from runtime import SkillContext, SkillExecutor, SkillRegistry

NORMALIZE = "common.math.normalize_vector"
TRANSFORM = "common.math.transform_points"
INTERPOLATE = "common.math.interpolate_segment"


def rotation_z(angle):
    """绕 z 轴旋转 angle 弧度（右手系）。"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rigid_transform(rotation=None, translation=None):
    """构造严格 SE(3) 齐次矩阵，缺省部分为单位旋转 / 零平移。"""
    transform = np.eye(4)
    if rotation is not None:
        transform[:3, :3] = rotation
    if translation is not None:
        transform[:3, 3] = translation
    return transform


class CommonVectorsTestBase(unittest.TestCase):
    """注册三个数学技能，并通过统一执行器验证契约。"""

    def setUp(self):
        self.registry = SkillRegistry()
        for cls in (NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill):
            self.registry.register(cls())
        self.executor = SkillExecutor(self.registry, SkillContext())

    def run_skill(self, skill_id, inputs):
        """执行技能并断言成功，返回 outputs。"""
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id} 执行失败: {result.error}")
        return result.outputs

    def assert_rejected(self, skill_id, inputs):
        """执行技能并断言以 ValidationError 失败。"""
        result = self.executor.execute(skill_id, inputs)
        self.assertFalse(result.success, f"{skill_id} 应拒绝非法输入: {inputs!r}")
        self.assertEqual(result.error_type, "ValidationError")
        return result


class TestNormalizeVector(CommonVectorsTestBase):
    def test_pythagorean_vector(self):
        out = self.run_skill(NORMALIZE, {"vector": np.array([3.0, 4.0, 0.0])})
        np.testing.assert_allclose(out["unit_vector"], [0.6, 0.8, 0.0], atol=1e-12)
        np.testing.assert_allclose(out["norm"], 5.0, atol=1e-12)
        self.assertEqual(out["unit_vector"].shape, (3,))
        np.testing.assert_allclose(np.linalg.norm(out["unit_vector"]), 1.0, atol=1e-12)

    def test_one_dimensional_vector_keeps_sign(self):
        out = self.run_skill(NORMALIZE, {"vector": np.array([-3.0])})
        np.testing.assert_allclose(out["unit_vector"], [-1.0], atol=1e-12)
        np.testing.assert_allclose(out["norm"], 3.0, atol=1e-12)

    def test_high_dimensional_vector(self):
        vector = np.arange(1.0, 6.0)  # [1, 2, 3, 4, 5]
        out = self.run_skill(NORMALIZE, {"vector": vector})
        expected_norm = float(np.sqrt(55.0))
        np.testing.assert_allclose(out["norm"], expected_norm, atol=1e-12)
        np.testing.assert_allclose(out["unit_vector"], vector / expected_norm, atol=1e-12)
        self.assertEqual(out["unit_vector"].shape, (5,))

    def test_zero_vector_rejected(self):
        self.assert_rejected(NORMALIZE, {"vector": np.zeros(3)})

    def test_nan_rejected(self):
        self.assert_rejected(NORMALIZE, {"vector": np.array([1.0, np.nan, 0.0])})

    def test_inf_rejected(self):
        self.assert_rejected(NORMALIZE, {"vector": np.array([1.0, np.inf, 0.0])})

    def test_two_dimensional_batch_normalized_per_row(self):
        """新增契约：(N,D) 批量输入逐行归一化，返回 (N,D) 与 (N,) 范数。"""
        out = self.run_skill(NORMALIZE, {"vector": np.array(
            [[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])})
        np.testing.assert_allclose(
            out["unit_vector"], [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], atol=1e-12)
        np.testing.assert_allclose(out["norm"], [5.0, 2.0], atol=1e-12)
        self.assertEqual(out["unit_vector"].shape, (2, 3))
        self.assertEqual(out["norm"].shape, (2,))
        # 批量中任意一行零向量时整批拒绝
        self.assert_rejected(NORMALIZE, {"vector": np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])})

    def test_empty_vector_rejected(self):
        self.assert_rejected(NORMALIZE, {"vector": np.array([])})

    def test_norm_below_default_eps_rejected(self):
        """1e-13 < 默认 eps=1e-12：数值零向量被拒绝。"""
        self.assert_rejected(NORMALIZE, {"vector": np.array([1e-13])})

    def test_norm_above_default_eps_accepted(self):
        out = self.run_skill(NORMALIZE, {"vector": np.array([1e-11])})
        np.testing.assert_allclose(out["unit_vector"], [1.0], atol=1e-12)
        np.testing.assert_allclose(out["norm"], 1e-11, rtol=1e-12, atol=0.0)

    def test_explicit_eps_relaxes_threshold(self):
        out = self.run_skill(NORMALIZE, {"vector": np.array([1e-13]), "eps": 1e-15})
        np.testing.assert_allclose(out["unit_vector"], [1.0], atol=1e-12)


class TestTransformPoints(CommonVectorsTestBase):
    def test_pure_translation(self):
        transform = rigid_transform(translation=[1.0, 2.0, 3.0])
        out = self.run_skill(TRANSFORM, {
            "transform": transform, "points": np.array([[0.0, 0.0, 0.0]]),
        })
        np.testing.assert_allclose(out["transformed"], [[1.0, 2.0, 3.0]], atol=1e-12)

    def test_pure_rotation_z_90_degrees(self):
        transform = rigid_transform(rotation=rotation_z(np.pi / 2.0))
        out = self.run_skill(TRANSFORM, {
            "transform": transform, "points": np.array([[1.0, 0.0, 0.0]]),
        })
        np.testing.assert_allclose(out["transformed"], [[0.0, 1.0, 0.0]], atol=1e-12)

    def test_rotation_and_translation(self):
        transform = rigid_transform(
            rotation=rotation_z(np.pi / 2.0), translation=[1.0, 0.0, 0.0],
        )
        out = self.run_skill(TRANSFORM, {
            "transform": transform, "points": np.array([[1.0, 0.0, 0.0]]),
        })
        np.testing.assert_allclose(out["transformed"], [[1.0, 1.0, 0.0]], atol=1e-12)

    def test_batch_two_points(self):
        transform = rigid_transform(translation=[0.5, -1.0, 2.0])
        points = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        out = self.run_skill(TRANSFORM, {"transform": transform, "points": points})
        self.assertEqual(out["transformed"].shape, (2, 3))
        np.testing.assert_allclose(
            out["transformed"], [[0.5, -1.0, 2.0], [1.5, 1.0, 5.0]], atol=1e-12,
        )

    def test_rigid_transform_preserves_distance(self):
        """成功判据：刚体变换保持点间欧氏距离。"""
        transform = rigid_transform(
            rotation=rotation_z(0.7), translation=[1.0, -2.0, 0.5],
        )
        points = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        out = self.run_skill(TRANSFORM, {"transform": transform, "points": points})
        before = float(np.linalg.norm(points[0] - points[1]))
        after = float(np.linalg.norm(out["transformed"][0] - out["transformed"][1]))
        np.testing.assert_allclose(after, before, atol=1e-12)

    def test_invalid_transform_shape_rejected(self):
        self.assert_rejected(TRANSFORM, {
            "transform": np.eye(3), "points": np.zeros((1, 3)),
        })

    def test_non_homogeneous_last_row_rejected(self):
        transform = np.eye(4)
        transform[3, :] = [0.0, 0.0, 0.0, 2.0]
        self.assert_rejected(TRANSFORM, {
            "transform": transform, "points": np.zeros((1, 3)),
        })

    def test_non_orthogonal_rotation_block_rejected(self):
        transform = np.eye(4)
        transform[:3, :3] = np.diag([1.0, 1.0, 2.0])
        self.assert_rejected(TRANSFORM, {
            "transform": transform, "points": np.zeros((1, 3)),
        })

    def test_reflection_det_minus_one_rejected(self):
        transform = np.eye(4)
        transform[:3, :3] = np.diag([1.0, 1.0, -1.0])
        self.assert_rejected(TRANSFORM, {
            "transform": transform, "points": np.zeros((1, 3)),
        })

    def test_nan_transform_rejected(self):
        transform = np.eye(4)
        transform[0, 3] = np.nan
        self.assert_rejected(TRANSFORM, {
            "transform": transform, "points": np.zeros((1, 3)),
        })

    def test_nan_points_rejected(self):
        points = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]])
        self.assert_rejected(TRANSFORM, {"transform": np.eye(4), "points": points})

    def test_empty_point_cloud_rejected(self):
        """空点集拒绝：与 MCP codec 的 (N,3)、N>=1 契约一致。"""
        self.assert_rejected(TRANSFORM, {
            "transform": np.eye(4), "points": np.empty((0, 3)),
        })

    def test_single_point_accepted(self):
        """新增契约：(3,) 单点与 (N,3) 点集兼容，输出保留输入秩。"""
        transform = rigid_transform(translation=[1.0, 2.0, 3.0])
        out = self.run_skill(TRANSFORM, {
            "transform": transform, "points": np.array([0.0, 0.0, 0.0]),
        })
        np.testing.assert_allclose(out["transformed"], [1.0, 2.0, 3.0], atol=1e-12)
        self.assertEqual(out["transformed"].shape, (3,))

    def test_three_dimensional_points_rejected(self):
        self.assert_rejected(TRANSFORM, {
            "transform": np.eye(4), "points": np.ones((2, 3, 1)),
        })

    def test_two_column_points_rejected(self):
        self.assert_rejected(TRANSFORM, {
            "transform": np.eye(4), "points": np.ones((2, 2)),
        })


class TestInterpolateSegment(CommonVectorsTestBase):
    def test_five_steps_include_endpoints(self):
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 2.0, 3.0])
        out = self.run_skill(INTERPOLATE, {"start": start, "end": end, "steps": 5})
        points = out["points"]
        self.assertEqual(points.shape, (5, 3))
        np.testing.assert_allclose(points[0], start, atol=1e-12)
        np.testing.assert_allclose(points[-1], end, atol=1e-12)
        expected = np.linspace(0.0, 1.0, 5)[:, None] * (end - start) + start
        np.testing.assert_allclose(points, expected, atol=1e-12)

    def test_two_steps_only_endpoints(self):
        start = np.array([1.0, 2.0])
        end = np.array([3.0, 6.0])
        out = self.run_skill(INTERPOLATE, {"start": start, "end": end, "steps": 2})
        points = out["points"]
        self.assertEqual(points.shape, (2, 2))
        np.testing.assert_allclose(points, [start, end], atol=1e-12)

    def test_single_step_rejected(self):
        self.assert_rejected(INTERPOLATE, {
            "start": np.zeros(3), "end": np.ones(3), "steps": 1,
        })

    def test_zero_steps_rejected(self):
        self.assert_rejected(INTERPOLATE, {
            "start": np.zeros(3), "end": np.ones(3), "steps": 0,
        })

    def test_too_many_steps_rejected(self):
        """steps 上限 1e6，用于防止一次性分配耗尽内存。"""
        self.assert_rejected(INTERPOLATE, {
            "start": np.zeros(3), "end": np.ones(3), "steps": 1000001,
        })

    def test_endpoint_shape_mismatch_rejected(self):
        self.assert_rejected(INTERPOLATE, {
            "start": np.zeros(3), "end": np.ones(2), "steps": 5,
        })

    def test_two_dimensional_endpoint_rejected(self):
        self.assert_rejected(INTERPOLATE, {
            "start": np.zeros((2, 3)), "end": np.ones((2, 3)), "steps": 5,
        })

    def test_nan_endpoint_rejected(self):
        self.assert_rejected(INTERPOLATE, {
            "start": np.array([0.0, np.nan, 0.0]), "end": np.ones(3), "steps": 5,
        })

    def test_one_dimensional_segment(self):
        out = self.run_skill(INTERPOLATE, {
            "start": np.array([0.0]), "end": np.array([1.0]), "steps": 3,
        })
        points = out["points"]
        self.assertEqual(points.shape, (3, 1))
        np.testing.assert_allclose(points, [[0.0], [0.5], [1.0]], atol=1e-12)

    def test_uniform_spacing(self):
        start = np.zeros(3)
        end = np.array([10.0, 20.0, 30.0])
        out = self.run_skill(INTERPOLATE, {"start": start, "end": end, "steps": 11})
        deltas = np.diff(out["points"], axis=0)
        np.testing.assert_allclose(deltas, np.tile([1.0, 2.0, 3.0], (10, 1)), atol=1e-12)


class TestMetadataContract(CommonVectorsTestBase):
    """Agent 可读契约字段不得为空，且与实现输入/输出一致。"""

    def test_normalize_declares_full_contract(self):
        meta = self.registry.get(NORMALIZE).metadata
        self.assertEqual(meta.inputs, {"vector": "np.ndarray"})
        self.assertEqual(meta.outputs, {"unit_vector": "np.ndarray", "norm": "np.ndarray"})
        self.assertIn("(N,D)", meta.output_semantics["unit_vector"])
        self.assertIn("(N,)", meta.output_semantics["norm"])
        self.assertEqual(
            meta.units, {"unit_vector": "dimensionless", "norm": "dimensionless"},
        )
        self.assertEqual(set(meta.output_semantics), {"unit_vector", "norm"})
        self.assertTrue(meta.scope.strip())
        self.assertTrue(meta.unsupported_conditions)
        self.assertTrue(meta.success_criteria)
        eps_spec = next(sp for sp in meta.parameter_specs if sp.name == "eps")
        self.assertFalse(eps_spec.required)
        self.assertEqual(eps_spec.default, 1e-12)
        self.assertEqual(tuple(eps_spec.value_range), (0.0, 1.0))

    def test_transform_declares_units_and_frame_requirement(self):
        meta = self.registry.get(TRANSFORM).metadata
        self.assertEqual(meta.units["points"], "m")
        self.assertEqual(meta.units["transformed"], "m")
        self.assertIn("T_target_source", meta.frame_requirement)
        self.assertEqual(set(meta.output_semantics), {"transformed"})
        self.assertTrue(meta.scope.strip())
        self.assertTrue(meta.unsupported_conditions)
        self.assertTrue(meta.success_criteria)

    def test_interpolate_declares_steps_spec(self):
        meta = self.registry.get(INTERPOLATE).metadata
        self.assertEqual(meta.units, {"points": "same as start/end"})
        self.assertIn("steps", meta.inputs)  # legacy 输入保留，spec 覆盖其契约
        steps_spec = next(sp for sp in meta.parameter_specs if sp.name == "steps")
        self.assertTrue(steps_spec.required)
        self.assertEqual(tuple(steps_spec.value_range), (2.0, 1000000.0))
        self.assertEqual(set(meta.output_semantics), {"points"})
        self.assertTrue(meta.unsupported_conditions)
        self.assertTrue(meta.success_criteria)


if __name__ == "__main__":
    unittest.main()
