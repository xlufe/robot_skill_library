"""Batch 1.1 PCA/几何退化测试。

每个用例显式给出输入、预期结果与判断依据。数值底噪只依赖双精度与
点数，不假设真实传感器噪声；``measurement_resolution_m`` 仅在调用方
提供时参与几何可分辨厚度判断。
"""
from itertools import product
import unittest

import numpy as np

from common.pointcloud.processing import estimate_object_geometry_from_points as estimate
from core import ValidationError, quat_to_rotmat

OLD_KEYS = {
    "centroid_m", "covariance_m2", "eigenvalues_m2", "relative_gaps",
    "rotation_matrix", "quaternion_xyzw", "obb_center_m", "dimensions_m",
    "frame_id", "method", "rank", "valid", "failure_reason",
    "orientation_ambiguous", "ambiguity_reasons", "continuous_ambiguity",
}
DIAGNOSTIC_KEYS = {
    "numerical_rank", "effective_rank", "independent_point_count",
    "relative_thickness", "rms_thickness_m", "relative_thickness_floor",
    "degeneracy_type", "geometry_reliable", "measurement_resolution_m",
    "min_observable_thickness_m", "thickness_observability",
}


def box_points(dims, center=(0., 0., 0.)):
    corners = np.array(list(product(*[[-d / 2, d / 2] for d in dims])), dtype=float)
    return corners + np.asarray(center, dtype=float)


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0., -axis[2], axis[1]],
                  [axis[2], 0., -axis[0]],
                  [-axis[1], axis[0], 0.]])
    return np.eye(3) + np.sin(angle) * K + (1. - np.cos(angle)) * (K @ K)


def slab_surface(dims, n=11):
    """上下两个面的规则采样，保留真实厚度 dims[2]。"""
    lx, ly, lz = dims
    x = np.linspace(-lx / 2, lx / 2, n)
    y = np.linspace(-ly / 2, ly / 2, n)
    xy = np.array(list(product(x, y)))
    top = np.column_stack([xy, np.full(len(xy), lz / 2)])
    bottom = np.column_stack([xy, np.full(len(xy), -lz / 2)])
    return np.vstack([top, bottom])


class PcaDegeneracyTests(unittest.TestCase):
    def test_three_non_collinear_points_are_affine_rank_two(self):
        # 输入: 3 个非共线点；预期: 独立点 3，但仿射秩上限为 2，不能构成三维几何。
        p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        r = estimate(p, "map")
        self.assertFalse(r["valid"])
        self.assertEqual(r["rank"], 2)
        self.assertEqual(r["numerical_rank"], 2)
        self.assertEqual(r["effective_rank"], 2)
        self.assertEqual(r["independent_point_count"], 3)
        self.assertEqual(r["degeneracy_type"], "coplanar")
        self.assertEqual(r["failure_reason"], "rank_deficient")
        self.assertIn("affine_rank_limited_by_independent_points", r["ambiguity_reasons"])
        self.assertFalse(r["geometry_reliable"])

    def test_exact_coplanar_cloud_is_coplanar(self):
        # 输入: z=0.5 的 10×10 平面网格；预期: 三维退化，不能返回有效三维盒。
        x, y = np.meshgrid(np.linspace(-1, 1, 10), np.linspace(-1, 1, 10))
        p = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, .5)])
        r = estimate(p, "map")
        self.assertFalse(r["valid"])
        self.assertEqual(r["effective_rank"], 2)
        self.assertEqual(r["degeneracy_type"], "coplanar")
        self.assertEqual(r["failure_reason"], "rank_deficient")
        self.assertIsNone(r["measurement_resolution_m"])

    def test_plane_with_tiny_noise_is_geometrically_degenerate(self):
        # 输入: 1m 尺度平面叠加 1e-9 m 高斯深度噪声，无分辨率信息。
        # 依据: 相对厚度低于双精度二阶矩底噪 sqrt(max(N,3)*eps)，数值秩虽为 3
        # 也不能把噪声厚度当作可靠三维结构。
        rng = np.random.default_rng(1234)
        xy = rng.uniform(-1, 1, (400, 2))
        p = np.column_stack([xy, .5 + rng.normal(0, 1e-9, len(xy))])
        r = estimate(p, "map")
        self.assertFalse(r["valid"])
        self.assertEqual(r["rank"], 3)
        self.assertEqual(r["effective_rank"], 3)
        self.assertEqual(r["degeneracy_type"], "coplanar")
        self.assertEqual(r["failure_reason"], "thickness_below_numerical_floor")
        self.assertLessEqual(r["relative_thickness"], r["relative_thickness_floor"])
        self.assertEqual(r["thickness_observability"], "below_numerical_floor")
        self.assertFalse(r["geometry_reliable"])
        self.assertTrue(r["continuous_ambiguity"])
        self.assertTrue(any("thickness_below_numerical_floor" in reason
                            for reason in r["ambiguity_reasons"]))

    def test_plane_noise_without_resolution_does_not_assume_sensor_noise(self):
        # 输入: 1e-6 m 深度噪声平面。无分辨率时不假定真实噪声，只按数值底噪判断，
        # 厚度高于底噪时保留为薄三维观测；给出 1e-4 m 分辨率后才判为不可分辨平面。
        rng = np.random.default_rng(4321)
        xy = rng.uniform(-1, 1, (400, 2))
        p = np.column_stack([xy, .5 + rng.normal(0, 1e-6, len(xy))])
        unknown = estimate(p, "map")
        self.assertTrue(unknown["valid"])
        self.assertEqual(unknown["degeneracy_type"], "none")
        self.assertEqual(unknown["thickness_observability"], "above_numerical_floor")
        resolved = estimate(p, "map", measurement_resolution_m=1e-4)
        self.assertFalse(resolved["valid"])
        self.assertEqual(resolved["degeneracy_type"], "coplanar")
        self.assertEqual(resolved["failure_reason"], "thickness_below_measurement_resolution")
        self.assertEqual(resolved["thickness_observability"], "below_measurement_resolution")
        self.assertEqual(resolved["measurement_resolution_m"], 1e-4)

    def test_exact_collinear_cloud_is_collinear(self):
        # 输入: 沿非坐标轴方向的精确共线点；预期: 有效秩 1，collinear。
        t = np.linspace(-1, 1, 20)
        p = np.column_stack([t, 2 * t, -t])
        r = estimate(p, "map")
        self.assertFalse(r["valid"])
        self.assertEqual(r["rank"], 1)
        self.assertEqual(r["effective_rank"], 1)
        self.assertEqual(r["degeneracy_type"], "collinear")
        self.assertEqual(r["failure_reason"], "rank_deficient")

    def test_perturbed_line_is_collinear_not_3d(self):
        # 输入: 直线叠加 1e-9 m 扰动；预期: 数值秩 3 但几何退化类型仍为 collinear。
        rng = np.random.default_rng(7)
        t = np.linspace(-1, 1, 100)
        p = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
        p = p + rng.normal(0, 1e-9, p.shape)
        r = estimate(p, "map")
        self.assertFalse(r["valid"])
        self.assertEqual(r["rank"], 3)
        self.assertEqual(r["degeneracy_type"], "collinear")
        self.assertEqual(r["failure_reason"], "thickness_below_numerical_floor")
        self.assertLessEqual(r["relative_thickness"], r["relative_thickness_floor"])

    def test_all_points_coincident(self):
        # 输入: 全部点坐标相同；预期: 秩 0，独立点 1，coincident，包围盒尺寸为 0。
        p = np.tile([1.5, -2., .3], (10, 1))
        r = estimate(p, "map")
        self.assertFalse(r["valid"])
        self.assertEqual(r["rank"], 0)
        self.assertEqual(r["effective_rank"], 0)
        self.assertEqual(r["independent_point_count"], 1)
        self.assertEqual(r["degeneracy_type"], "coincident")
        self.assertEqual(r["failure_reason"], "rank_deficient")
        np.testing.assert_array_equal(r["dimensions_m"], np.zeros(3))
        self.assertEqual(r["thickness_observability"], "degenerate_rank")

    def test_normal_box(self):
        # 输入: 轴对齐 2×3×4 长方体角点；预期: 有效三维，尺寸匹配。
        p = box_points([2., 3., 4.], center=[1., -2., .5])
        r = estimate(p, "map")
        self.assertTrue(r["valid"])
        self.assertTrue(r["geometry_reliable"])
        self.assertEqual(r["rank"], 3)
        self.assertEqual(r["effective_rank"], 3)
        self.assertEqual(r["independent_point_count"], 8)
        self.assertEqual(r["degeneracy_type"], "none")
        self.assertEqual(r["failure_reason"], "")
        self.assertEqual(r["thickness_observability"], "above_numerical_floor")
        np.testing.assert_allclose(np.sort(r["dimensions_m"]), [2., 3., 4.], atol=1e-12)
        np.testing.assert_allclose(r["centroid_m"], [1., -2., .5], atol=1e-12)
        self.assertTrue(OLD_KEYS.issubset(r))
        self.assertTrue(DIAGNOSTIC_KEYS.issubset(r))

    def test_rotated_box(self):
        # 输入: 任意轴旋转并平移的 2×3×4 长方体；预期: 尺寸不变，旋转矩阵属于 SO(3)。
        R = rotation([1., 2., 3.], .7)
        p = box_points([2., 3., 4.]) @ R.T + [7., -3., 2.]
        r = estimate(p, "map")
        self.assertTrue(r["valid"])
        self.assertEqual(r["degeneracy_type"], "none")
        np.testing.assert_allclose(np.sort(r["dimensions_m"]), [2., 3., 4.], atol=1e-10)
        np.testing.assert_allclose(r["rotation_matrix"].T @ r["rotation_matrix"], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(r["rotation_matrix"])), 1., places=12)
        np.testing.assert_allclose(quat_to_rotmat(r["quaternion_xyzw"]),
                                   r["rotation_matrix"], atol=1e-12)
        self.assertTrue(r["orientation_ambiguous"])

    def test_thin_but_real_slab(self):
        # 输入: 1×1×0.001m 上下表面采样；预期: 无分辨率时有效；
        # 1e-4m 分辨率下仍可分辨；1e-2m 分辨率下不可分辨。
        p = slab_surface([1., 1., 1e-3])
        free = estimate(p, "map")
        self.assertTrue(free["valid"])
        self.assertEqual(free["degeneracy_type"], "none")
        self.assertGreater(free["relative_thickness"], free["relative_thickness_floor"])
        self.assertAlmostEqual(free["dimensions_m"][2], 1e-3, places=9)
        fine = estimate(p, "map", measurement_resolution_m=1e-4)
        self.assertTrue(fine["valid"])
        self.assertEqual(fine["thickness_observability"], "above_measurement_resolution")
        coarse = estimate(p, "map", measurement_resolution_m=1e-2)
        self.assertFalse(coarse["valid"])
        self.assertEqual(coarse["degeneracy_type"], "coplanar")
        self.assertEqual(coarse["failure_reason"], "thickness_below_measurement_resolution")

    def test_sphere_cloud(self):
        # 输入: Fibonacci 球面 300 点；预期: 有效三维但连续旋转歧义。
        n = 300
        i = np.arange(n) + .5
        phi = np.arccos(1 - 2 * i / n)
        theta = np.pi * (1 + 5 ** .5) * i
        p = np.column_stack([np.cos(theta) * np.sin(phi),
                             np.sin(theta) * np.sin(phi), np.cos(phi)])
        r = estimate(p, "map")
        self.assertTrue(r["valid"])
        self.assertEqual(r["effective_rank"], 3)
        self.assertEqual(r["degeneracy_type"], "none")
        self.assertTrue(r["continuous_ambiguity"])
        self.assertTrue(r["orientation_ambiguous"])
        self.assertTrue(any("close" in reason for reason in r["ambiguity_reasons"]))
        self.assertGreater(r["relative_thickness"], .99)
        self.assertTrue(np.all(r["dimensions_m"] > 1.8))

    def test_cylinder_cloud(self):
        # 输入: 半径 1、高 1 的圆柱侧面 128 点两圈；预期: 有效三维，轴向/径向近似对称。
        a = np.arange(128) * 2 * np.pi / 128
        ring = np.column_stack([np.cos(a), np.sin(a)])
        p = np.vstack([np.column_stack([ring, np.full(len(a), -.5)]),
                       np.column_stack([ring, np.full(len(a), .5)])])
        r = estimate(p, "map")
        self.assertTrue(r["valid"])
        self.assertEqual(r["effective_rank"], 3)
        self.assertEqual(r["degeneracy_type"], "none")
        self.assertTrue(r["continuous_ambiguity"])
        self.assertTrue(any("close" in reason for reason in r["ambiguity_reasons"]))
        np.testing.assert_allclose(np.sort(r["dimensions_m"]), [1., 2., 2.], atol=.05)

    def test_large_offset_small_object(self):
        # 输入: 0.1×0.05×0.02m 长方体平移到 1e6 m 量级；预期: 与无偏移结果一致。
        base = box_points([.1, .05, .02])
        reference = estimate(base, "map")
        offset = np.array([1e6, -2e6, .5e6])
        shifted = estimate(base + offset, "map")
        self.assertTrue(shifted["valid"])
        self.assertEqual(shifted["degeneracy_type"], "none")
        np.testing.assert_allclose(shifted["dimensions_m"], reference["dimensions_m"],
                                   atol=1e-9, rtol=0)
        np.testing.assert_allclose(shifted["centroid_m"], offset, atol=1e-9, rtol=0)
        self.assertAlmostEqual(shifted["relative_thickness"],
                               reference["relative_thickness"], places=12)

    def test_scale_invariance(self):
        # 输入: 同一 2×3×4 长方体按 1e-3/1/1e3 缩放；预期: 有效性与相对厚度不变。
        ratios, results = [], []
        for scale in (1e-3, 1., 1e3):
            r = estimate(box_points([2 * scale, 3 * scale, 4 * scale]), "map")
            self.assertTrue(r["valid"])
            self.assertEqual(r["degeneracy_type"], "none")
            ratios.append(r["relative_thickness"])
            results.append(r)
        np.testing.assert_allclose(ratios, ratios[0], atol=1e-12, rtol=0)
        self.assertEqual({r["continuous_ambiguity"] for r in results}, {False})
        self.assertEqual(len({r["relative_thickness_floor"] for r in results}), 1)

    def test_same_cloud_different_measurement_resolutions(self):
        # 输入: 2mm 厚薄板；预期: 分辨率 1e-4m 有效、2.5e-3m 无效、未提供则按数值底噪有效。
        p = slab_surface([1., 1., 2e-3])
        unknown = estimate(p, "map")
        fine = estimate(p, "map", measurement_resolution_m=1e-4)
        coarse = estimate(p, "map", measurement_resolution_m=2.5e-3)
        self.assertTrue(unknown["valid"])
        self.assertTrue(fine["valid"])
        self.assertEqual(fine["min_observable_thickness_m"], 1e-4)
        self.assertEqual(fine["thickness_observability"], "above_measurement_resolution")
        self.assertFalse(coarse["valid"])
        self.assertEqual(coarse["failure_reason"], "thickness_below_measurement_resolution")
        self.assertEqual(coarse["degeneracy_type"], "coplanar")
        self.assertEqual(coarse["min_observable_thickness_m"], 2.5e-3)

    def test_occlusion_and_nonuniform_sampling(self):
        # 输入: 缺少 +z 面的 1×2×3 盒表面并叠加局部密集采样。
        # 预期: 仍支持三维盒；仅描述可见样本，质心随采样密度偏移。
        rng = np.random.default_rng(2)
        parts = []
        for sign in (-.5, .5):
            u, v = rng.uniform(-1, 1, 200), rng.uniform(-1.5, 1.5, 200)
            parts.append(np.column_stack([np.full(200, sign), u, v]))
        for sign in (-1., 1.):
            u, v = rng.uniform(-.5, .5, 200), rng.uniform(-1.5, 1.5, 200)
            parts.append(np.column_stack([u, np.full(200, sign), v]))
        u, v = rng.uniform(-.5, .5, 200), rng.uniform(-1, 1, 200)
        parts.append(np.column_stack([u, v, np.full(200, -1.5)]))
        parts.append(rng.normal(loc=[-.45, -.9, -1.4], scale=.03, size=(300, 3)))
        p = np.vstack(parts)
        r = estimate(p, "map")
        self.assertTrue(r["valid"])
        self.assertTrue(r["geometry_reliable"])
        self.assertEqual(r["effective_rank"], 3)
        self.assertEqual(r["degeneracy_type"], "none")
        np.testing.assert_allclose(r["centroid_m"], p.mean(axis=0), atol=1e-12)
        local = (p - r["obb_center_m"]) @ r["rotation_matrix"]
        self.assertTrue(np.all(np.abs(local) <= r["dimensions_m"] / 2 + 1e-9))
        self.assertIn("visible_samples_only", r["ambiguity_reasons"])
        self.assertNotIn("pose", r)
        self.assertGreater(np.linalg.norm(r["centroid_m"]), .1)

    def test_invalid_measurement_resolution_parameter(self):
        p = box_points([1., 1., 1.])
        for bad in (0, -1, np.inf, np.nan, True, "0.1"):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                estimate(p, "map", measurement_resolution_m=bad)
        r = estimate(p, "map", measurement_resolution_m=None)
        self.assertIsNone(r["measurement_resolution_m"])
        self.assertTrue(r["valid"])


if __name__ == "__main__":
    unittest.main()