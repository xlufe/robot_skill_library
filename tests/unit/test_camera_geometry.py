import unittest
import numpy as np

from core import Pose, ValidationError
from common.geometry.camera import project_points, unproject_pixels
from skills.perception import PixelToWorldPointSkill, DepthToPointCloudSkill


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.k = dict(fx=250., fy=200., cx=100., cy=80., width=200, height=160)
        self.pose = Pose(np.array([1., -2., 3.]), np.array([0., 0., 2**-.5, 2**-.5]), frame_id="map")

    def test_reference_and_roundtrip(self):
        p = np.array([[.8, -1.9, 5.], [1., -2., 4.]])
        r = project_points(p, "map", self.k, self.pose)
        np.testing.assert_allclose(r["pixels"], [[112.5, 100], [100, 80]])
        np.testing.assert_allclose(r["depth_m"], [2, 1])
        u = unproject_pixels(r["pixels"], r["depth_m"], self.k, self.pose)
        np.testing.assert_allclose(u["points"], p, atol=1e-12)
        self.assertEqual(u["frame_id"], "map")
        np.testing.assert_allclose(project_points(p[0], "map", self.k, self.pose)["pixels"],
                                   r["pixels"][:1])

    def test_matches_original_point_and_image(self):
        uv = np.array([2., 1.])
        old = PixelToWorldPointSkill().run(dict(pixel=uv, depth_m=1.,
                                               camera_intrinsics=self.k, camera_pose=self.pose))
        self.assertTrue(old.success, old.error)
        im = np.zeros((2, 3))
        im[1, 2] = 1.
        depth = DepthToPointCloudSkill().run(dict(depth_m=im, camera_intrinsics=self.k, camera_pose=self.pose))
        p = unproject_pixels(uv, [1.], self.k, self.pose)["points"]
        np.testing.assert_allclose(p[0], old.outputs["world_point"])
        np.testing.assert_allclose(p, depth.outputs["point_cloud"])

    def test_invalid_depth_and_indices(self):
        px = np.array([[0, 0], [1, 2], [2, 3], [200, 0], [10, 160], [-1, 1],
                       [1, 1], [1, 2], [3, 3], [np.nan, 0], [np.inf, 0]])
        d = [1., 0., -3., 1., 1., 1., np.nan, np.inf, 2., 1., 2.]
        a = unproject_pixels(px, d, self.k, self.pose)
        np.testing.assert_array_equal(a["indices"], [0, 8])
        np.testing.assert_array_equal(a["valid_mask"], np.isin(np.arange(11), [0, 8]))
        self.assertEqual(len(a["points"]), 2)

    def test_behind_and_bounds(self):
        pts = [[0, 0, 1], [0, 0, 0], [0, 0, -1], [np.inf, 0, 1], [np.nan, 0, 1],
               [1, 2, 1], [0, 0, .02]]
        r = project_points(pts, "camera", self.k, Pose.identity("camera"))
        np.testing.assert_array_equal(r["indices"], [0, 6])
        np.testing.assert_array_equal(r["valid_mask"], [1, 0, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(r["depth_m"], [1, .02])

    def test_invalid_camera(self):
        for k in [dict(self.k, fx=0), dict(self.k, distortion=[1., .5]), dict(self.k, fy=-1), dict(self.k, cx=np.inf),
                  dict(self.k, cy=np.nan), dict(self.k, width=True), dict(fx=1),
                  dict(fx=1, fy=1, cx=0, cy=0, width=10)]:
            with self.subTest(k=k), self.assertRaises(ValidationError):
                project_points([], "map", k, self.pose)
        with self.assertRaises(ValidationError):
            project_points([[1, 2, 3]], "other", self.k, self.pose)
        with self.assertRaises(ValidationError):
            unproject_pixels([[1, 2]], [], self.k, self.pose)
        with self.assertRaises(ValidationError):
            unproject_pixels([[1, 2]], [1], self.k, Pose(np.zeros(3), valid=False))

    def test_empty(self):
        a = project_points([], "map", self.k, self.pose)
        b = unproject_pixels([], [], self.k, self.pose)
        self.assertEqual(a["pixels"].shape, (0, 2))
        self.assertEqual(b["points"].shape, (0, 3))
        self.assertEqual(len(b["indices"]), 0)

    def test_batch(self):
        rng = np.random.default_rng(802)
        uv = rng.uniform(1, 150, (20000, 2))
        z = rng.uniform(.2, 4., len(uv))
        pts = unproject_pixels(uv, z, self.k, self.pose)["points"]
        out = project_points(pts, "map", self.k, self.pose)
        np.testing.assert_allclose(out["pixels"], uv, atol=1e-10)
        np.testing.assert_allclose(out["depth_m"], z, atol=1e-12)
