"""Batch 1.1 SciPy 可选后端对照验证。

SciPy 不属于 Library 核心依赖；本文件在未安装 SciPy 时显式跳过正向路径。
安装隔离 SciPy 后运行同一文件可验证 cKDTree 与 NumPy 精确后端的数值一致性。
数值容差依据：k≤8 个欧氏距离在 float64 下求和/平均的舍入误差为 O(k·eps)；
在坐标量级 O(1..10) 时绝对误差实测约 1e-16，取绝对与相对容差 1e-12 留足裕量。
"""
import importlib.util
import sys
import unittest
from unittest import mock

import numpy as np

from common.pointcloud.processing import remove_outliers
from core import ValidationError

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
ATOL = 1e-12
RTOL = 1e-12


def brute_force_means(points, k, rows=None):
    points = np.asarray(points, dtype=float)
    rows = range(len(points)) if rows is None else rows
    out = {}
    for i in rows:
        d = np.linalg.norm(points - points[i], axis=1)
        d = np.delete(d, i)
        out[i] = float(np.sort(d)[:k].mean())
    return out


def assert_same_outputs(tc, a, b):
    tc.assertEqual(a["backend"], "numpy")
    tc.assertEqual(b["backend"], "scipy")
    np.testing.assert_allclose(a["mean_distances_m"], b["mean_distances_m"],
                               atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(a["threshold_m"], b["threshold_m"],
                               atol=ATOL, rtol=RTOL)
    np.testing.assert_array_equal(a["valid_mask"], b["valid_mask"])
    np.testing.assert_array_equal(a["indices"], b["indices"])
    np.testing.assert_array_equal(a["points"], b["points"])
    tc.assertEqual(a["frame_id"], b["frame_id"])
    tc.assertEqual(set(a), set(b))


class ScipyBackendFailurePathTests(unittest.TestCase):
    def test_missing_scipy_is_explicit_validation_error_not_success(self):
        # 模拟 SciPy 不可导入：backend=scipy 必须明确失败，不能回退或假装成功。
        p = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [12., 0., 0.]])
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.spatial": None}):
            with self.assertRaisesRegex(ValidationError, "scipy"):
                remove_outliers(p, "map", k=2, backend="scipy")
        self.assertTrue(remove_outliers(p, "map", k=2, backend="numpy")["valid_mask"].any())


@unittest.skipUnless(HAS_SCIPY, "scipy optional backend not installed in this environment")
class ScipyBackendNumericTests(unittest.TestCase):
    def test_sizes_100_1000_10000(self):
        # 输入: 固定种子高斯点云 100/1000/10000 点，k=8, std_ratio=1。
        # 预期: 两个后端近邻平均距离、阈值、保留数、索引、掩码和输出点云一致。
        rng = np.random.default_rng(2024)
        for n in (100, 1000, 10000):
            with self.subTest(n=n):
                p = rng.normal(size=(n, 3))
                a = remove_outliers(p, "map", k=8, std_ratio=1., backend="numpy")
                b = remove_outliers(p, "map", k=8, std_ratio=1., backend="scipy")
                assert_same_outputs(self, a, b)
                sample_rows = [0, 1, n // 2, n - 1]
                reference = brute_force_means(p, 8, rows=sample_rows)
                for i, expected in reference.items():
                    self.assertAlmostEqual(b["mean_distances_m"][i], expected, places=12)
                    self.assertAlmostEqual(a["mean_distances_m"][i], expected, places=12)
                self.assertEqual(len(a["points"]), len(a["indices"]))
                self.assertEqual(len(b["points"]), len(b["indices"]))
                self.assertEqual(len(b["indices"]), int(a["valid_mask"].sum()))
                self.assertGreater(len(a["indices"]), 0)
                self.assertLess(len(a["indices"]), len(p))

    def test_duplicate_points_and_equal_distance_neighbors(self):
        # 输入: (1) 150 点其中前 30 点各重复 5 次；(2) 5×5×4 等距网格 100 点；
        # (3) 12 个全重合点。预期: 自身按索引排除规则一致，重复/等距邻居不改变结果。
        rng = np.random.default_rng(77)
        base = rng.normal(size=(150, 3))
        duplicated = np.vstack([base, np.repeat(base[:30], 5, axis=0)])
        grid = np.array([[x, y, z] for x in range(5) for y in range(5) for z in range(4)],
                        dtype=float)
        coincident = np.tile([.25, -.5, 1.], (12, 1))
        for name, p, k in (("duplicated", duplicated, 8), ("grid", grid, 6),
                           ("coincident", coincident, 5)):
            with self.subTest(name=name):
                a = remove_outliers(p, "map", k=k, std_ratio=1., backend="numpy")
                b = remove_outliers(p, "map", k=k, std_ratio=1., backend="scipy")
                assert_same_outputs(self, a, b)
                reference = brute_force_means(p, k, rows=[0, len(p) // 2, len(p) - 1])
                for i, expected in reference.items():
                    self.assertAlmostEqual(b["mean_distances_m"][i], expected, places=12)
        self.assertTrue(np.all(remove_outliers(coincident, "map", k=5, std_ratio=1.,
                                               backend="scipy")["mean_distances_m"] == 0))

    def test_near_threshold_samples(self):
        # 输入: 直线型点云，按 NumPy 结果反解 std_ratio 使指定点的平均距离恰等于阈值。
        # 预期: 阈值下方 1e-6 相对裕量保留、上方剔除，两后端判断一致，边界处相等。
        p = np.array([[0., 0., 0.], [0., 0., 0.], [.1, 0., 0.], [.3, .1, 0.],
                      [1., 2., 0.], [5., 0., 1.], [10., 2., 3.], [20., 0., .5]])
        k = 2
        base = remove_outliers(p, "map", k=k, std_ratio=0., backend="numpy")
        means = base["mean_distances_m"]
        mu, sigma = float(means.mean()), float(means.std())
        j = int(np.argmax(means))
        ratio0 = (float(means[j]) - mu) / sigma
        self.assertGreater(ratio0, 0)
        at = [remove_outliers(p, "map", k=k, std_ratio=ratio0, backend=backend)
              for backend in ("numpy", "scipy")]
        below = [remove_outliers(p, "map", k=k, std_ratio=ratio0 - 1e-6, backend=backend)
                 for backend in ("numpy", "scipy")]
        above = [remove_outliers(p, "map", k=k, std_ratio=ratio0 + 1e-6, backend=backend)
                 for backend in ("numpy", "scipy")]
        assert_same_outputs(self, at[0], at[1])
        assert_same_outputs(self, below[0], below[1])
        assert_same_outputs(self, above[0], above[1])
        self.assertIn(j, at[0]["indices"])
        self.assertNotIn(j, below[0]["indices"])
        self.assertIn(j, above[0]["indices"])
        self.assertLessEqual(abs(at[0]["threshold_m"] - means[j]), ATOL)

    def test_scaling_and_frame_metadata(self):
        # 输入: 尺度 1e-3 与 1e3 的同一形状点云。预期: 两后端一致且阈值随尺度线性缩放。
        base = np.random.default_rng(4).normal(size=(120, 3))
        results = []
        for scale in (1e-3, 1e3):
            p = base * scale
            a = remove_outliers(p, "frame", k=4, std_ratio=.5, backend="numpy")
            b = remove_outliers(p, "frame", k=4, std_ratio=.5, backend="scipy")
            assert_same_outputs(self, a, b)
            np.testing.assert_allclose(a["mean_distances_m"] / scale,
                                       remove_outliers(base, "frame", k=4, std_ratio=.5)["mean_distances_m"],
                                       atol=1e-11, rtol=1e-11)
            results.append(b["threshold_m"])
        self.assertAlmostEqual(results[1] / results[0], 1e6, places=4)


if __name__ == "__main__":
    unittest.main()