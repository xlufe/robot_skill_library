from itertools import product
import unittest
import numpy as np

from common.pointcloud.processing import estimate_object_geometry_from_points as estimate
from core import ValidationError


class GeometryTests(unittest.TestCase):
    def test_rotated_asymmetric_box(self):
        t = .37
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        p = np.array(list(product([-3., 3.], [-2., 2.], [-1., 1.]))) @ R.T + [7, 3, 2]
        r = estimate(p, "optical")
        self.assertTrue(r["valid"])
        self.assertFalse(r["continuous_ambiguity"])
        self.assertTrue(r["orientation_ambiguous"])
        np.testing.assert_allclose(r["dimensions_m"], [6, 4, 2])
        np.testing.assert_allclose(r["obb_center_m"], [7, 3, 2])
        np.testing.assert_allclose(r["covariance_m2"], R @ np.diag([9, 4, 1]) @ R.T, atol=1e-12)
        np.testing.assert_allclose(np.abs(R.T @ r["rotation_matrix"]), np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r["rotation_matrix"]), 1.)

    def test_centroid_differs_from_box_center(self):
        p = np.array(list(product([-3., 3.], [-2., 2.], [-1., 1.])))
        r = estimate(np.vstack([p, [2, 0, 0], [2, 0, 0]]), "view")
        np.testing.assert_allclose(r["centroid_m"], [.4, 0, 0])
        np.testing.assert_allclose(r["obb_center_m"], 0, atol=1e-12)
        self.assertNotIn("pose", r)

    def test_symmetry_and_near_equal_axes(self):
        a = np.arange(32)*np.pi/16
        ring = np.column_stack([np.cos(a), np.sin(a), np.ones(32)])
        cylinder = np.vstack([ring, ring * [1, 1, -1]])
        sphere = np.vstack([np.eye(3), -np.eye(3)])
        for p in [cylinder, sphere, sphere*[1.01, 1., .6]]:
            r = estimate(p, "sensor")
            self.assertTrue(r["continuous_ambiguity"])
            self.assertTrue(any("close" in reason for reason in r["ambiguity_reasons"]))

    def test_degeneracy_and_invalid_inputs(self):
        for p, rank in [(np.eye(3), 2), (np.arange(12).reshape(4, 3), 1), (np.ones((4, 3)), 0)]:
            a = estimate(p, "camera")
            self.assertFalse(a["valid"])
            self.assertEqual(a["rank"], rank)
            self.assertEqual(a["failure_reason"], "rank_deficient")
        for points in [np.empty((0, 3)), [[1, 2, 3]], [[0, 0, np.nan]]*4]:
            with self.assertRaises(ValidationError):
                estimate(points, "camera")
        with self.assertRaises(ValidationError):
            estimate(np.eye(3), "camera", ambiguity_ratio=1.)
