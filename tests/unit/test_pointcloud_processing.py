import importlib.util
import time
import unittest
import numpy as np
from core import ValidationError
from common.pointcloud.processing import (pass_through_filter, remove_outliers,
                                           segment_plane, voxel_downsample)


class PointCloudTests(unittest.TestCase):
    def test_voxel_centroids_and_inverse(self):
        p = np.array([[-.2, 0, 0], [-.6, 0, 0], [0, 0, 0], [1, 1, 0], [.5, 0, 0]])
        a = voxel_downsample(p, "map", 1.)
        np.testing.assert_allclose(a["points"], [[-.4, 0, 0], [.25, 0, 0], [1, 1, 0]])
        np.testing.assert_array_equal(a["point_to_voxel"], [0, 0, 1, 2, 1])
        np.testing.assert_array_equal(a["counts"], [2, 2, 1])
        b = voxel_downsample(p, "map", 1.)
        np.testing.assert_array_equal(a["points"], b["points"])

    def test_closed_filter_and_empty(self):
        p = [[1, 0, 0], [2, 0, 0], [3, 0, 0]]
        np.testing.assert_array_equal(pass_through_filter(p, "base", "x", 1, 2)["indices"], [0, 1])
        empty = pass_through_filter(p, "base", "x", 4, 4)
        self.assertEqual(empty["points"].shape, (0, 3))
        self.assertFalse(empty["valid_mask"].any())
        self.assertEqual(voxel_downsample([], "base", .1)["points"].shape, (0, 3))

    def test_reject_bad_parameters(self):
        for x in [0, -1, True, np.inf, np.nan, 1e-30]:
            with self.assertRaises(ValidationError):
                voxel_downsample([[1, 2, 3]], "map", x)
        for p in [[[1, 2]], [[np.inf, 0, 0]], [[0, np.nan, 0]], [[1j, 0, 2]]]:
            with self.assertRaises(ValidationError):
                voxel_downsample(p, "map", 1.)
        for args in [("map", "t", 0, 1), ("", "z", 0, 1), ("world", "y", 1, 0)]:
            with self.assertRaises(ValidationError):
                pass_through_filter([], *args)

    def test_outliers_exact(self):
        p = np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0], [12., 0, 0]])
        r = remove_outliers(p, "map", k=2)
        np.testing.assert_allclose(r["mean_distances_m"], [1.5, 1., 1.5, 10.5])
        np.testing.assert_array_equal(r["indices"], [0, 1, 2])
        if importlib.util.find_spec("scipy") is None:
            with self.assertRaisesRegex(ValidationError, "scipy"):
                remove_outliers(p, "map", k=2, backend="scipy")
        else:
            t = remove_outliers(p, "map", k=2, backend="scipy")
            np.testing.assert_allclose(t["mean_distances_m"], r["mean_distances_m"])

    def test_bad_neighbors(self):
        for kw in [dict(k=0), dict(k=3), dict(k=1, std_ratio=-.1), dict(k=1, backend="x")]:
            with self.assertRaises(ValidationError):
                remove_outliers(np.eye(3), "map", **kw)

    def test_plane_consensus(self):
        xy = np.random.default_rng(1).normal(size=(100, 2))
        z = .1*xy[:, 0] + .3*xy[:, 1] + .4
        p = np.vstack([np.column_stack([xy, z]), [0, 0, 4], [2, 3, -1]])
        a = segment_plane(p, "map", .001, seed=8)
        b = segment_plane(p, "map", .001, seed=8)
        self.assertTrue(a["valid"])
        np.testing.assert_array_equal(a["plane"], b["plane"])
        np.testing.assert_array_equal(a["outlier_indices"], [100, 101])
        np.testing.assert_allclose(a["plane"], np.array([-.1, -.3, 1, -.4])/np.sqrt(1.1))
        self.assertLess(a["rms_m"], 1e-12)

    def test_plane_rejections(self):
        for p, reason in [([], "insufficient_points"), (np.zeros((3, 3)), "duplicate_points"),
                          (np.arange(15).reshape(5, 3), "collinear_points")]:
            r = segment_plane(p, "map", .01)
            self.assertFalse(r["valid"])
            self.assertIsNone(r["plane"])
            self.assertEqual(r["failure_reason"], reason)
        for kw in [dict(iterations=0), dict(seed=-1), dict(seed=.1)]:
            with self.assertRaises(ValidationError):
                segment_plane(np.eye(3), "map", .001, **kw)
        with self.assertRaises(ValidationError):
            segment_plane(np.eye(3), "map", 0.)

    def test_large_batch_and_bounded_knn(self):
        p = np.random.default_rng(74).normal(size=(100000, 3))
        start = time.perf_counter()
        r = voxel_downsample(p, "map", .2)
        self.assertEqual(r["counts"].sum(), len(p))
        np.testing.assert_allclose((r["points"]*r["counts"][:, None]).sum(0), p.sum(0), atol=1e-8)
        subset = p[:4096]
        knn = remove_outliers(subset, "map", k=8)
        for i in [0, 1000, 4095]:
            expected = np.sort(np.linalg.norm(subset - subset[i], axis=1))[1:9].mean()
            self.assertAlmostEqual(knn["mean_distances_m"][i], expected)
        print("100k voxel + 4096 KNN seconds", round(time.perf_counter()-start, 4))
