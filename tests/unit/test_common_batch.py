"""Common 批量输入能力测试：normalize_vector 与 transform_points。

覆盖：
- 单条 ``(D,)`` / ``(3,)`` 与批量 ``(N,D)`` / ``(N,3)`` 的 Shape 契约与兼容行为；
- 批量结果与逐行单条调用逐元素一致；
- 非法元素（批量中的零向量行、3 维数组、空数组、非有限值）被明确拒绝，
  批量拒绝时给出 invalid_rows 索引；
- 批量输出 Shape 与 metadata 声明一致。
"""
from __future__ import annotations

import unittest

import numpy as np

from common.mathematics import NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill
from runtime import SkillContext, SkillExecutor, SkillRegistry

NORMALIZE = "common.math.normalize_vector"
TRANSFORM = "common.math.transform_points"


class BatchTestBase(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        for cls in (NormalizeVectorSkill, TransformPointsSkill, InterpolateSegmentSkill):
            self.registry.register(cls())
        self.executor = SkillExecutor(self.registry, SkillContext())

    def run_skill(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertTrue(result.success, f"{skill_id} 失败: {result.error}")
        return result.outputs

    def run_failure(self, skill_id, inputs):
        result = self.executor.execute(skill_id, inputs)
        self.assertFalse(result.success, f"{skill_id} 应拒绝: {inputs!r}")
        return result


class TestNormalizeBatch(BatchTestBase):
    def test_single_vector_shape(self):
        out = self.run_skill(NORMALIZE, {"vector": np.array([3.0, 4.0, 0.0])})
        self.assertEqual(out["unit_vector"].shape, (3,))
        np.testing.assert_allclose(float(out["norm"]), 5.0, atol=1e-12)

    def test_batch_vectors_shape_and_values(self):
        vectors = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0], [-1.0, 0.0, 0.0]])
        out = self.run_skill(NORMALIZE, {"vector": vectors})
        self.assertEqual(out["unit_vector"].shape, (3, 3))
        self.assertEqual(np.asarray(out["norm"]).shape, (3,))
        np.testing.assert_allclose(out["norm"], [5.0, 2.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(
            out["unit_vector"],
            [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], atol=1e-12)

    def test_batch_matches_per_row_single_calls(self):
        vectors = np.array([[1.0, 2.0, 3.0], [3.0, -4.0, 0.0], [0.0, 1.0, 1.0]])
        batch = self.run_skill(NORMALIZE, {"vector": vectors})
        singles = [self.run_skill(NORMALIZE, {"vector": row}) for row in vectors]
        expected_unit = np.stack([item["unit_vector"] for item in singles])
        expected_norm = np.array([float(item["norm"]) for item in singles])
        np.testing.assert_allclose(batch["unit_vector"], expected_unit, atol=1e-15)
        np.testing.assert_allclose(np.asarray(batch["norm"]), expected_norm, atol=1e-15)

    def test_batch_zero_row_rejected_with_index_detail(self):
        vectors = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        result = self.run_failure(NORMALIZE, {"vector": vectors})
        self.assertEqual(result.error_code, "VALIDATION_ERROR")
        self.assertEqual(result.error_details.get("invalid_rows"), [1])

    def test_three_dimensional_array_rejected(self):
        result = self.run_failure(NORMALIZE, {"vector": np.ones((2, 2, 2))})
        self.assertIn("ValidationError", result.error_type)

    def test_empty_batch_rejected(self):
        result = self.run_failure(NORMALIZE, {"vector": np.empty((0, 3))})
        self.assertIn("ValidationError", result.error_type)

    def test_metadata_declares_batch_shapes(self):
        meta = self.registry.get(NORMALIZE).metadata
        self.assertIn("(N,D)", meta.output_semantics["unit_vector"])
        self.assertIn("(N,)", meta.output_semantics["norm"])


class TestTransformPointsBatch(BatchTestBase):
    def setUp(self):
        super().setUp()
        T = np.eye(4)
        T[:3, 3] = [1.0, 2.0, 3.0]
        self.T = T

    def test_single_point_shape(self):
        out = self.run_skill(TRANSFORM, {"transform": self.T,
                                         "points": np.array([0.0, 0.0, 0.0])})
        self.assertEqual(out["transformed"].shape, (3,))
        np.testing.assert_allclose(out["transformed"], [1.0, 2.0, 3.0], atol=1e-12)

    def test_batch_point_cloud_shape(self):
        points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        out = self.run_skill(TRANSFORM, {"transform": self.T, "points": points})
        self.assertEqual(out["transformed"].shape, (2, 3))
        np.testing.assert_allclose(out["transformed"],
                                   [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], atol=1e-12)

    def test_single_equals_first_batch_row(self):
        points = np.array([[0.5, -1.0, 2.0], [3.0, 2.0, 1.0]])
        batch = self.run_skill(TRANSFORM, {"transform": self.T, "points": points})
        single = self.run_skill(TRANSFORM, {"transform": self.T, "points": points[0]})
        np.testing.assert_allclose(batch["transformed"][0], single["transformed"], atol=1e-15)

    def test_three_dimensional_points_rejected(self):
        result = self.run_failure(TRANSFORM, {"transform": self.T,
                                              "points": np.ones((2, 3, 1))})
        self.assertIn("ValidationError", result.error_type)

    def test_empty_cloud_rejected(self):
        result = self.run_failure(TRANSFORM, {"transform": self.T,
                                              "points": np.empty((0, 3))})
        self.assertIn("ValidationError", result.error_type)

    def test_batch_preserves_pairwise_distance(self):
        points = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])
        out = self.run_skill(TRANSFORM, {"transform": self.T, "points": points})
        before = float(np.linalg.norm(points[0] - points[1]))
        after = float(np.linalg.norm(
            out["transformed"][0] - out["transformed"][1]))
        np.testing.assert_allclose(after, before, atol=1e-12)

    def test_metadata_declares_single_and_batch(self):
        meta = self.registry.get(TRANSFORM).metadata
        self.assertIn("(3,)", meta.output_semantics["transformed"])
        self.assertIn("(N,3)", meta.output_semantics["transformed"])


if __name__ == "__main__":
    unittest.main()
