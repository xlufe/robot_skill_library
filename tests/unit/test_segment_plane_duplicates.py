"""Batch 1.1 RANSAC 重复点处理测试。

设计约定：采样、共识评分与 SVD 重拟合在唯一坐标集上进行（不按重复次数加权）；
最终残差掩码作用于全部原始输入点，因此内外索引始终完整互补并对应原始行。
"""
import unittest

import numpy as np

from common.pointcloud.processing import segment_plane


def plane_points(n, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-1, 1, (n, 2))
    z = .2 * xy[:, 0] - .3 * xy[:, 1] + .5
    return np.column_stack([xy, z])


def expected_plane():
    normal = np.array([-.2, .3, 1.]) / np.sqrt(1.13)
    return normal, -0.5 / np.sqrt(1.13)


def assert_partition(tc, result, n):
    inl, out = result["inlier_indices"], result["outlier_indices"]
    tc.assertEqual(len(inl), len(np.unique(inl)))
    tc.assertEqual(len(out), len(np.unique(out)))
    tc.assertFalse(set(inl.tolist()) & set(out.tolist()))
    np.testing.assert_array_equal(np.sort(np.r_[inl, out]), np.arange(n))
    tc.assertTrue(np.issubdtype(inl.dtype, np.integer))
    tc.assertTrue(np.issubdtype(out.dtype, np.integer))


class SegmentPlaneDuplicateTests(unittest.TestCase):
    def test_single_duplicate_in_10000_points(self):
        # 输入: 9999 个唯一平面点 + 1 个重复点。预期: 拟合成功，重复点不导致拒绝。
        base = plane_points(9999, seed=11)
        p = np.vstack([base, base[0]])
        self.assertEqual(len(np.unique(p, axis=0)), 9999)
        r = segment_plane(p, "map", 1e-5, seed=4)
        self.assertTrue(r["valid"])
        self.assertEqual(r["failure_reason"], "")
        self.assertEqual(r["failure_detail"], "")
        self.assertEqual(r["unique_point_count"], 9999)
        self.assertEqual(r["duplicate_point_count"], 1)
        self.assertEqual(len(r["inlier_indices"]), 10000)
        self.assertEqual(len(r["outlier_indices"]), 0)
        normal, offset = expected_plane()
        np.testing.assert_allclose(r["normal"], normal, atol=1e-9)
        np.testing.assert_allclose(r["plane"], np.r_[normal, offset], atol=1e-9)
        self.assertLess(r["rms_m"], 1e-12)
        assert_partition(self, r, len(p))

    def test_duplicate_rates_10_50_90_percent(self):
        # 输入: 分别构造 10%、50%、90% 重复率（全部为平面内重复点）。
        # 预期: 三种重复率均拟合正确，独立点数/重复点数准确，平面参数与去重后一致。
        configs = [(0.10, 90, 10), (0.50, 50, 50), (0.90, 20, 180)]
        normal, offset = expected_plane()
        for rate, unique_n, dup_n in configs:
            with self.subTest(rate=rate):
                base = plane_points(unique_n, seed=21 + unique_n)
                dup = base[np.arange(dup_n) % len(base)]
                p = np.vstack([base, dup])
                self.assertAlmostEqual(dup_n / len(p), rate)
                r = segment_plane(p, "map", 1e-5, seed=6)
                self.assertTrue(r["valid"])
                self.assertEqual(r["unique_point_count"], unique_n)
                self.assertEqual(r["duplicate_point_count"], dup_n)
                np.testing.assert_allclose(r["normal"], normal, atol=1e-9)
                np.testing.assert_allclose(r["plane"], np.r_[normal, offset], atol=1e-9)
                self.assertEqual(len(r["inlier_indices"]), len(p))
                assert_partition(self, r, len(p))
                ref = segment_plane(base, "map", 1e-5, seed=6)
                np.testing.assert_allclose(r["normal"], ref["normal"], atol=1e-12)
                np.testing.assert_allclose(r["plane"], ref["plane"], atol=1e-12)
                np.testing.assert_allclose(r["rms_m"], ref["rms_m"], atol=1e-15)

    def test_all_points_coincident_still_rejected(self):
        # 输入: 全部点相同。预期: valid=false，failure_reason 保留 duplicate_points，
        # failure_detail 区分 all_points_coincident。
        p = np.tile([0., 0., 0.], (10, 1))
        r = segment_plane(p, "map", 1e-3)
        self.assertFalse(r["valid"])
        self.assertEqual(r["failure_reason"], "duplicate_points")
        self.assertEqual(r["failure_detail"], "all_points_coincident")
        self.assertEqual(r["unique_point_count"], 1)
        self.assertEqual(r["duplicate_point_count"], 9)
        self.assertIsNone(r["plane"])
        self.assertIsNone(r["normal"])
        self.assertEqual(len(r["inlier_indices"]), 0)
        np.testing.assert_array_equal(r["outlier_indices"], np.arange(10))
        self.assertIsNone(r["rms_m"])

    def test_two_independent_points_rejected(self):
        # 输入: 仅两个不同坐标（带重复）。预期: 独立点不足，failure_detail 区分。
        p = np.vstack([np.zeros((3, 3)), np.tile([1., 0., 0.], (2, 1))])
        r = segment_plane(p, "map", 1e-3)
        self.assertFalse(r["valid"])
        self.assertEqual(r["failure_reason"], "duplicate_points")
        self.assertEqual(r["failure_detail"], "insufficient_unique_points")
        self.assertEqual(r["unique_point_count"], 2)
        self.assertEqual(r["duplicate_point_count"], 3)
        np.testing.assert_array_equal(r["outlier_indices"], np.arange(5))

    def test_three_independent_noncollinear_points_valid(self):
        # 输入: 3 个非共线唯一点（另测每点重复 3 次）。预期: 可唯一确定平面并成功拟合。
        base = np.array([[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]])
        for p in (base, np.repeat(base, 3, axis=0)):
            with self.subTest(n=len(p)):
                r = segment_plane(p, "map", 1e-3, seed=0)
                self.assertTrue(r["valid"])
                self.assertEqual(r["unique_point_count"], 3)
                self.assertEqual(r["duplicate_point_count"], len(p) - 3)
                self.assertEqual(r["failure_detail"], "")
                np.testing.assert_allclose(r["normal"], [0., 0., 1.], atol=1e-12)
                np.testing.assert_allclose(r["plane"], [0., 0., 1., -1.], atol=1e-12)
                self.assertAlmostEqual(float(np.linalg.norm(r["normal"])), 1., places=12)
                self.assertLess(r["rms_m"], 1e-12)
                assert_partition(self, r, len(p))

    def test_collinear_groups_mixed_with_plane_points(self):
        # 输入: 80 个 z=0 平面点 + 15 个沿 z 轴共线点 + 10 个沿 x 轴共线点。
        # 预期: 选择 80 点主平面，共线点作为外点，退化采样被跳过。
        rng = np.random.default_rng(5)
        xy = rng.uniform(-1, 1, (80, 2))
        plane = np.column_stack([xy, np.zeros(80)])
        z_line = np.column_stack([np.full(15, 3.), np.full(15, 4.), np.linspace(1, 2, 15)])
        x_line = np.column_stack([np.linspace(-2, 2, 10), np.full(10, -5.), np.full(10, 2.)])
        p = np.vstack([plane, z_line, x_line])
        r = segment_plane(p, "map", 1e-5, seed=12)
        self.assertTrue(r["valid"])
        np.testing.assert_allclose(r["normal"], [0., 0., 1.], atol=1e-9)
        np.testing.assert_allclose(r["plane"], [0., 0., 1., 0.], atol=1e-9)
        np.testing.assert_array_equal(r["inlier_indices"], np.arange(80))
        np.testing.assert_array_equal(r["outlier_indices"], np.arange(80, 105))
        assert_partition(self, r, len(p))

    def test_degenerate_sample_triples_are_skipped(self):
        # 输入: 与上例同类的混合点云；预期: 存在种子使退化三点采样实际发生并被跳过，
        # 所有种子仍返回同一个有效平面。
        rng = np.random.default_rng(9)
        xy = rng.uniform(-1, 1, (70, 2))
        plane = np.column_stack([xy, np.zeros(70)])
        z_line = np.column_stack([np.full(18, 2.), np.full(18, -3.), np.linspace(.2, 2.5, 18)])
        x_line = np.column_stack([np.linspace(-2, 2, 12), np.full(12, 4.), np.full(12, 1.5)])
        p = np.vstack([plane, z_line, x_line])
        skipped_seed = None
        for seed in range(60):
            r = segment_plane(p, "map", 1e-5, seed=seed)
            self.assertTrue(r["valid"])
            self.assertEqual(r["failure_detail"], "")
            np.testing.assert_allclose(r["normal"], [0., 0., 1.], atol=1e-9)
            if r["degenerate_sample_count"] > 0:
                skipped_seed = seed
                break
        self.assertIsNotNone(skipped_seed, "应存在包含退化三点采样的随机种子")
        r = segment_plane(p, "map", 1e-5, seed=skipped_seed)
        self.assertGreater(r["degenerate_sample_count"], 0)
        self.assertTrue(r["valid"])

    def test_duplicate_outlier_interference(self):
        # 输入: 30 个平面点 + 同一个离群点重复 500 次。预期: 重复离群点不得按数量
        # 放大共识分数，仍选中 z=0 平面，500 份离群副本全部保持外点。
        rng = np.random.default_rng(8)
        xy = rng.uniform(-1, 1, (30, 2))
        plane = np.column_stack([xy, np.zeros(30)])
        outlier = np.tile([0., 0., 5.], (500, 1))
        p = np.vstack([plane, outlier])
        r = segment_plane(p, "map", 1e-5, seed=3)
        self.assertTrue(r["valid"])
        self.assertEqual(r["unique_point_count"], 31)
        self.assertEqual(r["duplicate_point_count"], 499)
        np.testing.assert_allclose(r["normal"], [0., 0., 1.], atol=1e-9)
        np.testing.assert_allclose(r["plane"], [0., 0., 1., 0.], atol=1e-9)
        np.testing.assert_array_equal(r["inlier_indices"], np.arange(30))
        np.testing.assert_array_equal(r["outlier_indices"], np.arange(30, 530))
        assert_partition(self, r, len(p))

    def test_seed_reproducibility_and_dedup_consistency(self):
        # 输入: 同一带重复与离群点云。预期: 同种子结果逐项一致；与唯一点集拟合的
        # 法向量及平面参数一致（去重不改变几何解）。
        base = plane_points(60, seed=3)
        outliers = np.array([[0., 0., 4.], [2., 3., -1.]])
        unique = np.vstack([base, outliers])
        p = np.vstack([unique, base[:15], base[:5], outliers[:1]])
        a = segment_plane(p, "map", 1e-5, seed=17)
        b = segment_plane(p, "map", 1e-5, seed=17)
        ref = segment_plane(unique, "map", 1e-5, seed=17)
        for key in ("valid", "plane", "normal", "inlier_indices", "outlier_indices",
                    "rms_m", "unique_point_count", "duplicate_point_count",
                    "degenerate_sample_count", "failure_reason", "failure_detail"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertTrue(a["valid"])
        np.testing.assert_allclose(a["normal"], ref["normal"], atol=1e-12)
        np.testing.assert_allclose(a["plane"], ref["plane"], atol=1e-12)
        np.testing.assert_allclose(a["rms_m"], ref["rms_m"], atol=1e-15)
        self.assertEqual(a["unique_point_count"], len(unique))
        self.assertEqual(a["duplicate_point_count"], len(p) - len(unique))
        assert_partition(self, a, len(p))

    def test_original_index_integrity_and_shuffle(self):
        # 输入: 打乱顺序的混合点云（含重复点）。预期: 内外索引严格对应原始行，
        # 独立按平面方程验证残差分类，重复坐标组归属一致，打乱不改变几何解。
        rng = np.random.default_rng(16)
        base = plane_points(45, seed=13)
        outliers = np.array([[0., 0., 4.], [1.5, -1., -2.]])
        p = np.vstack([base, base[:10], outliers, outliers[:1], base[:5]])
        order = rng.permutation(len(p))
        shuffled = p[order]
        r = segment_plane(shuffled, "map", 1e-5, seed=23)
        self.assertTrue(r["valid"])
        assert_partition(self, r, len(shuffled))
        residual = np.abs(shuffled @ r["normal"] + r["plane"][3])
        np.testing.assert_array_equal(r["inlier_indices"], np.flatnonzero(residual <= 1e-5))
        np.testing.assert_array_equal(r["outlier_indices"], np.flatnonzero(residual > 1e-5))
        # 同一坐标的所有副本必须同属内点或同属外点。
        _, inverse = np.unique(shuffled, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        mask = np.zeros(len(shuffled), dtype=bool)
        mask[r["inlier_indices"]] = True
        for group in np.unique(inverse):
            self.assertEqual(len(set(mask[inverse == group].tolist())), 1)
        original = segment_plane(p, "map", 1e-5, seed=23)
        np.testing.assert_allclose(r["normal"], original["normal"], atol=1e-12)
        np.testing.assert_allclose(r["plane"], original["plane"], atol=1e-12)
        self.assertEqual(r["unique_point_count"], original["unique_point_count"])
        self.assertEqual(r["duplicate_point_count"], original["duplicate_point_count"])
        mask_original = np.zeros(len(p), dtype=bool)
        mask_original[original["inlier_indices"]] = True
        np.testing.assert_array_equal(mask, mask_original[order])

    def test_failure_outputs_keep_contract(self):
        # 输入: 空点云与精确共线点云。预期: 保留既有失败原因与完整失败字段。
        empty = segment_plane(np.empty((0, 3)), "map", 1e-3)
        self.assertFalse(empty["valid"])
        self.assertEqual(empty["failure_reason"], "insufficient_points")
        self.assertTrue(empty["failure_detail"])
        line = segment_plane(np.arange(15).reshape(5, 3), "map", 1e-3)
        self.assertFalse(line["valid"])
        self.assertEqual(line["failure_reason"], "collinear_points")
        self.assertEqual(line["failure_detail"], "all_unique_points_collinear")
        self.assertEqual(line["unique_point_count"], 5)
        self.assertEqual(line["duplicate_point_count"], 0)
        self.assertEqual(set(line), {
            "valid", "failure_reason", "failure_detail", "frame_id", "plane",
            "normal", "inlier_indices", "outlier_indices", "rms_m",
            "unique_point_count", "duplicate_point_count", "degenerate_sample_count"})
        for key in ("table", "desktop", "ground", "semantic"):
            self.assertNotIn(key, line)


if __name__ == "__main__":
    unittest.main()