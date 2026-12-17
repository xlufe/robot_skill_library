"""Run only against an isolated, local copy of the old roboskills package."""
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(sys.argv[1]).resolve())]
from roboskills.perception import camera as old
from common.geometry.camera import project_points, unproject_pixels
from common.pointcloud import processing as pc
from core import Pose
from tests.unit.model_import_fixtures import URDF, MJCF, oracle
from roboskills.core.urdf import load_urdf as original_urdf
from roboskills.core.mjcf import load_mjcf as original_mjcf
from runtime.robot_models import load_mjcf, load_urdf
from common.kinematics.core_3d import forward_kinematics_3d

K = dict(fx=100, fy=100, cx=50, cy=50)
p = [[0, 0, 1], [.25, .1, 2], [0, 0, -1]]
legacy = np.array(old.project_points(K, p)["pixels"])
new = project_points(p, "base", K, Pose.identity("base"))
np.testing.assert_allclose(legacy[:2, :2], new["pixels"])
np.testing.assert_array_equal(new["indices"], [0, 1])
assert legacy.shape == (3, 3) and legacy[2, 2] == -1
uv, z = [[0, 0], [50, 50], [5, 5]], [1., 0., 2.]
legacy = old.unproject_pixels(K, uv, z)
new = unproject_pixels(uv, z, K, Pose.identity("base"))
np.testing.assert_allclose(legacy["points"], new["points"])
assert "indices" not in legacy and new["indices"].tolist() == [0, 2]
cloud = np.random.default_rng(13).normal(size=(150, 3))*[3, 2, .7]
for fn, kwargs, kwargs2 in [
    ("voxel_downsample", dict(voxel_size=.5), dict(voxel_size_m=.5)),
    ("pass_through_filter", dict(axis="z", minimum=-1., maximum=.4),
     dict(axis="z", minimum_m=-1., maximum_m=.4)),
    ("remove_outliers", dict(k=4), dict(k=4))]:
    legacy = getattr(old, fn)(cloud.tolist(), **kwargs)
    new = getattr(pc, fn)(cloud, "view", **kwargs2)
    np.testing.assert_allclose(legacy["points"], new["points"], atol=1e-12)
legacy = old.estimate_object_pose(cloud.tolist())
new = pc.estimate_object_geometry_from_points(cloud, "view")
np.testing.assert_allclose(legacy["size"], new["dimensions_m"])
np.testing.assert_allclose(legacy["position"], new["obb_center_m"])
assert "centroid_m" not in legacy and new["orientation_ambiguous"]
plane = [[0, 0, 1], [1, 0, 1], [0, 1, 1], [2, 2, 1], [0, 0, 4]]
legacy = old.segment_plane(plane)
new = pc.segment_plane(plane, "view", .01)
np.testing.assert_array_equal(legacy["inliers"], new["inlier_indices"])
assert new["rms_m"] < 1e-12
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / "arm.xml"
    q = np.array([.4, .1])
    path.write_text(URDF, encoding="utf8")
    u = load_urdf(path, base_link="base", end_effector_link="tool")
    np.testing.assert_allclose(original_urdf(path, tip="tool").fk(q), oracle(q), atol=1e-12)
    np.testing.assert_allclose(forward_kinematics_3d(q, u).end_effector_pose.to_transform_matrix(),
                               oracle(q), atol=1e-12)
    path.write_text(MJCF, encoding="utf8")
    m = load_mjcf(path, base_link="base", end_effector_link="tool")
    # Without compiler.angle, legacy treats 90 degrees as 90 radians.
    assert not np.allclose(original_mjcf(path, tip="tool").fk(q), oracle(q))
    np.testing.assert_allclose(forward_kinematics_3d(q, m).end_effector_pose.to_transform_matrix(),
                               oracle(q), atol=1e-12)
print("PASS: seven geometry functions, URDF, MJCF")
