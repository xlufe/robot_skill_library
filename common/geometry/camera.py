"""Calibrated optical frame (+Z forward, +X right, +Y down). SI units."""
from numbers import Integral, Real
import numpy as np
from core import Pose, ValidationError
from common._validation import require_homogeneous_transform
from common.mathematics.skills import transform_points


def pinhole_xyz(u, v, z, fx, fy, cx, cy):
    """Shared scalar/array inverse projection for registered perception skills."""
    return (u - cx) * z / fx, (v - cy) * z / fy, z


def _rows(value, dim):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu":
        raise ValidationError("需要实数数组")
    if a.shape in ((0,), (dim,)):
        a = a.reshape(-1, dim)
    if a.ndim != 2 or a.shape[1] != dim:
        raise ValidationError("数组列数错误", columns=dim)
    return a.astype(float, copy=False)


def _camera(intr, pose):
    if not isinstance(intr, dict):
        raise ValidationError("需要针孔内参字典")
    if set(intr) - {"fx", "fy", "cx", "cy", "width", "height"}:
        raise ValidationError("仅支持无畸变针孔内参及可选宽高")
    values = [intr.get(key) for key in ("fx", "fy", "cx", "cy")]
    if any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) for x in values):
        raise ValidationError("内参 fx/fy/cx/cy 必须为有限实数")
    if min(values[:2]) <= 0:
        raise ValidationError("焦距必须为正")
    if "width" in intr or "height" in intr:
        for k in ("width", "height"):
            n = intr.get(k)
            if not isinstance(n, Integral) or isinstance(n, bool) or n <= 0:
                raise ValidationError("width 和 height 须成对提供正整数")
    if not isinstance(pose, Pose) or not pose.valid or not isinstance(pose.frame_id, str) or not pose.frame_id.strip():
        raise ValidationError("需要有效的 T_target_camera 和非空目标坐标系")
    require_homogeneous_transform(pose.to_transform_matrix(), "camera_pose")
    return values


def _visible(uv, intr):
    keep = np.isfinite(uv).all(axis=1)
    if "width" in intr:
        keep &= ((uv >= 0) & (uv < [intr["width"], intr["height"]])).all(axis=1)
    return keep


def project_points(points, frame_id, camera_intrinsics, camera_pose):
    """Project from the stated target frame. Return compact values and original indices."""
    fx, fy, cx, cy = _camera(camera_intrinsics, camera_pose)
    if frame_id != camera_pose.frame_id:
        raise ValidationError("输入点参考系与 T_target_camera 的目标系不符")
    p = _rows(points, 3)
    ids = np.flatnonzero(np.isfinite(p).all(axis=1))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        xyz = transform_points(camera_pose.inverse().to_transform_matrix(), p[ids]) if ids.size else p[ids]
        z = xyz[:, 2]
        uv = xyz[:, :2] / z[:, None] * [fx, fy] + [cx, cy]
    good = _visible(uv, camera_intrinsics) & np.isfinite(z) & (z > 0)
    mask = np.zeros(len(p), dtype=bool)
    mask[ids[good]] = True
    return dict(pixels=uv[good], depth_m=z[good], valid_mask=mask,
                indices=ids[good], frame_id=frame_id)


def unproject_pixels(pixels, depth_m, camera_intrinsics, camera_pose):
    """Map compact valid pixel rows to the parent frame of the camera."""
    fx, fy, cx, cy = _camera(camera_intrinsics, camera_pose)
    uv = _rows(pixels, 2)
    z = np.asarray(depth_m)
    if z.dtype.kind not in "fiu" or z.shape != (len(uv),):
        raise ValidationError("depth_m 必须是每个像素对应一个深度的一维实数数组")
    mask = _visible(uv, camera_intrinsics) & np.isfinite(z) & (z > 0)
    ids = np.flatnonzero(mask)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        xyz = np.column_stack(pinhole_xyz(*uv[ids].T, z[ids], fx, fy, cx, cy))
        good = np.isfinite(xyz).all(axis=1)
        ids, xyz = ids[good], xyz[good]
        if ids.size:
            xyz = transform_points(camera_pose.to_transform_matrix(), xyz)
    good = np.isfinite(xyz).all(axis=1)
    mask[:] = False
    mask[ids[good]] = True
    return dict(points=xyz[good], indices=ids[good], valid_mask=mask, frame_id=camera_pose.frame_id)
