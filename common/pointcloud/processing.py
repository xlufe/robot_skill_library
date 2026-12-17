"""Geometry of observed points. No sensor acquisition, semantic inference or control."""
from numbers import Integral, Real

import numpy as np
from core import ValidationError, rotmat_to_quat
from common._validation import as_finite_array


def cloud(points, frame_id):
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValidationError("需要明确的点云坐标系")
    try:
        data = np.asarray(points)
    except (ValueError, TypeError) as err:
        raise ValidationError("无效点云数组") from err
    if data.dtype.kind not in "fiu":
        raise ValidationError("点云须为实数数组")
    p = as_finite_array(data, "points", allow_empty=True)
    if p.shape == (0,):
        p = p.reshape(0, 3)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValidationError("需要有限 N×3 点云")
    return p


def _real(x, key):
    if not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x):
        raise ValidationError("需要有限实数", parameter=key)
    return float(x)


def _integer(x, minimum, key):
    if not isinstance(x, Integral) or isinstance(x, bool) or x < minimum:
        raise ValidationError("整数参数无效", parameter=key, minimum=minimum)


def voxel_downsample(points, frame_id, voxel_size_m):
    p = cloud(points, frame_id)
    size = _real(voxel_size_m, "voxel_size_m")
    if size <= 0:
        raise ValidationError("体素边长必须大于零")
    with np.errstate(over="ignore"):
        cells = np.floor(p / size)
    if np.any(np.abs(cells) >= 2**53):
        raise ValidationError("体素坐标超出精确整数范围")
    keys, inv, counts = np.unique(cells.astype(np.int64), axis=0, return_inverse=True,
                                  return_counts=True)
    inv = inv.reshape(-1)
    centers = np.zeros((len(keys), 3))
    np.add.at(centers, inv, p / counts[inv, None])
    return dict(points=centers, voxel_keys=keys, point_to_voxel=inv, counts=counts,
                frame_id=frame_id)


def _subset(p, mask, frame_id):
    return dict(points=p[mask], indices=np.flatnonzero(mask), valid_mask=mask,
                frame_id=frame_id)


def pass_through_filter(points, frame_id, axis, minimum_m, maximum_m):
    p = cloud(points, frame_id)
    lo, hi = _real(minimum_m, "minimum_m"), _real(maximum_m, "maximum_m")
    if axis not in ("x", "y", "z") or lo > hi:
        raise ValidationError("需要 x/y/z 和有序的闭区间")
    v = p[:, "xyz".index(axis)]
    return _subset(p, (lo <= v) & (v <= hi), frame_id)


def _knn_mean(p, k, backend):
    n = len(p)
    if backend == "scipy":
        try:
            from scipy.spatial import cKDTree
        except ImportError as exc:
            raise ValidationError("scipy 后端需单独安装可选依赖 scipy") from exc
        tree = cKDTree(p)
        block = max(1, 262144 // (k + 1))
        means = np.empty(n)
        for i in range(0, n, block):
            q = p[i:i + block]
            d, idx = tree.query(q, k=k + 1)
            # Explicitly exclude each query row's own index (same rule as NumPy),
            # rather than assuming the first returned neighbor is self; this keeps
            # duplicate coordinates and equal-distance ties consistent.
            self_idx = np.arange(i, i + len(q))[:, None]
            d = np.where(idx == self_idx, np.inf, d)
            means[i:i + block] = np.sort(d, axis=1)[:, :k].mean(axis=1)
        return means
    if backend != "numpy":
        raise ValidationError("backend 仅支持 numpy 或 scipy")
    # Exact search, O(n²) time. At most 262144 distance pairs per block
    # for n <= 262144, otherwise just one row. No global distance matrix.
    block = max(1, min(128, 262144 // n))
    means = np.empty(n)
    for i in range(0, n, block):
        q = p[i:i + block]
        delta = q[:, None, :] - p[None, :, :]
        sq = np.einsum("ijk,ijk->ij", delta, delta)
        idx = np.arange(len(q))
        sq[idx, i + idx] = np.inf
        sq.partition(k - 1, axis=1)
        means[i:i + block] = np.sqrt(sq[:, :k]).mean(axis=1)
    return means


def remove_outliers(points, frame_id, k=8, std_ratio=1., backend="numpy"):
    p = cloud(points, frame_id)
    _integer(k, 1, "k")
    ratio = _real(std_ratio, "std_ratio")
    if k >= len(p) or ratio < 0:
        raise ValidationError("要求 1 ≤ k < N 且 std_ratio ≥ 0")
    means = _knn_mean(p, k, backend)
    threshold = float(means.mean() + ratio * means.std())
    if not np.isfinite(threshold):
        raise ValidationError("点距统计溢出")
    return dict(_subset(p, means <= threshold, frame_id),
                mean_distances_m=means, threshold_m=threshold, backend=backend)


def _canonical(v):
    return -v if v[np.argmax(np.abs(v))] < 0 else v


def _rank(centered):
    return int(np.linalg.matrix_rank(centered))


def _plane_result(frame_id, *, valid, failure_reason="", failure_detail="",
                  normal=None, plane=None, inlier_indices=None, outlier_indices=None,
                  rms_m=None, unique_point_count=0, duplicate_point_count=0,
                  degenerate_sample_count=0, total_points=0):
    return dict(
        valid=bool(valid), failure_reason=failure_reason, failure_detail=failure_detail,
        frame_id=frame_id, plane=plane, normal=normal,
        inlier_indices=(np.empty(0, dtype=int) if inlier_indices is None else inlier_indices),
        outlier_indices=(np.arange(total_points) if outlier_indices is None
                         else outlier_indices),
        rms_m=rms_m, unique_point_count=int(unique_point_count),
        duplicate_point_count=int(duplicate_point_count),
        degenerate_sample_count=int(degenerate_sample_count))


def segment_plane(points, frame_id, distance_threshold_m, iterations=128, seed=0):
    """RANSAC plane fit on unique coordinates, mapped back to original rows.

    Sampling, consensus scoring and SVD refitting use unique coordinates without
    duplicate multiplicity weights. The final residual mask/rms is evaluated on
    every original point so inlier/outlier indices partition the input exactly.
    """
    p = cloud(points, frame_id)
    eps = _real(distance_threshold_m, "distance_threshold_m")
    _integer(iterations, 1, "iterations")
    _integer(seed, 0, "seed")
    if eps <= 0:
        raise ValidationError("平面内点距离阈值必须为正")

    total = len(p)
    unique = np.unique(p, axis=0) if total else np.empty((0, 3))
    unique_count = int(len(unique))
    duplicate_count = int(total - unique_count)

    def reject(reason, detail="", degenerate_samples=0):
        return _plane_result(
            frame_id, valid=False, failure_reason=reason, failure_detail=detail,
            unique_point_count=unique_count, duplicate_point_count=duplicate_count,
            degenerate_sample_count=degenerate_samples, total_points=total)

    if total < 3:
        return reject("insufficient_points", "fewer_than_three_points")
    if unique_count < 3:
        detail = "all_points_coincident" if unique_count == 1 else "insufficient_unique_points"
        # 兼容既有失败原因字段；failure_detail 区分全重合与仅两个独立点。
        return reject("duplicate_points", detail)
    if _rank(unique - unique.mean(axis=0)) < 2:
        return reject("collinear_points", "all_unique_points_collinear")

    rng = np.random.default_rng(seed)
    best, score = None, (2, -np.inf)
    degenerate_samples = 0
    for _ in range(iterations):
        a, b, c = unique[rng.choice(unique_count, 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm <= 1e-12 * np.linalg.norm(b - a) * np.linalg.norm(c - a):
            degenerate_samples += 1
            continue
        n /= norm
        d = np.abs(unique @ n - a @ n)
        mask = d <= eps
        # 唯一点集评分：重复点不按数量放大共识分数。
        quality = (int(mask.sum()), -float(d[mask] @ d[mask]))
        if quality > score:
            best, score = mask, quality
    if best is None or int(best.sum()) < 3:
        return reject("no_consensus", "no_non_degenerate_sample", degenerate_samples)
    sample = unique[best]
    center = sample.mean(axis=0)
    if _rank(sample - center) < 2:
        return reject("degenerate_consensus", "inliers_collinear", degenerate_samples)
    _, _, vt = np.linalg.svd(sample - center, full_matrices=False)
    normal = _canonical(vt[-1])
    offset = -float(normal @ center)

    unique_residual = unique @ normal + offset
    unique_mask = np.abs(unique_residual) <= eps
    if int(unique_mask.sum()) < 3 or _rank(
            unique[unique_mask] - unique[unique_mask].mean(axis=0)) < 2:
        return reject("degenerate_consensus", "final_unique_inliers_collinear",
                      degenerate_samples)
    residual = p @ normal + offset
    mask = np.abs(residual) <= eps
    inliers = np.flatnonzero(mask)
    outliers = np.flatnonzero(~mask)
    return _plane_result(
        frame_id, valid=True, normal=normal, plane=np.r_[normal, offset],
        inlier_indices=inliers, outlier_indices=outliers,
        rms_m=float(np.sqrt(np.mean(residual[mask] ** 2))),
        unique_point_count=unique_count, duplicate_point_count=duplicate_count,
        degenerate_sample_count=degenerate_samples, total_points=total)


def estimate_object_geometry_from_points(points, frame_id, ambiguity_ratio=0.05,
                                         measurement_resolution_m=None):
    """PCA enclosure of observed samples. Axis signs never identify object polarity.

    ``rank`` keeps the existing numerical matrix-rank contract. ``effective_rank``
    additionally respects the affine rank limit of the distinct observed points.
    Degeneracy is reported separately for floating-point thickness floor and for
    a caller-supplied ``measurement_resolution_m``; no sensor noise is assumed.
    """
    p = cloud(points, frame_id)
    tol = _real(ambiguity_ratio, "ambiguity_ratio")
    resolution = None
    if measurement_resolution_m is not None:
        resolution = _real(measurement_resolution_m, "measurement_resolution_m")
        if resolution <= 0:
            raise ValidationError("measurement_resolution_m 必须大于零",
                                  parameter="measurement_resolution_m")
    if len(p) < 3 or not 0 <= tol < 1:
        raise ValidationError("至少需三个点且 ambiguity_ratio 应在 [0,1)")
    mean = p.mean(axis=0)
    x = p - mean
    covariance = x.T @ x / len(p)
    if not np.isfinite(covariance).all():
        raise ValidationError("协方差溢出")
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(0., values[::-1])
    a, b = _canonical(vectors[:, 2]), _canonical(vectors[:, 1])
    R = np.column_stack([a, b, np.cross(a, b)])
    local = x @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    center = mean + R @ ((lo + hi) / 2)
    dimensions = hi - lo

    # 数值诊断使用去中心坐标的 SVD，避免协方差平方条件数夸大或压扁小奇异值。
    singular = np.linalg.svd(x, compute_uv=False)
    singular = np.pad(singular, (0, max(0, 3 - len(singular))))[:3]
    if not np.isfinite(singular).all():
        raise ValidationError("奇异值溢出")
    eps = np.finfo(float).eps
    n = len(p)
    smax = float(singular[0])
    # 同时考虑相对奇异值容差与坐标表示/去均值舍入的绝对尺度，
    # 使大坐标平移下的微小舍入不会把重合点云误判为正秩。
    coordinate_scale = float(np.max(np.abs(p)))
    roundoff_sv = max(n, 3) * eps * np.sqrt(n) * coordinate_scale
    numerical_tolerance = max(max(n, 3) * eps * smax, roundoff_sv)
    numerical_rank = (int(np.count_nonzero(singular > numerical_tolerance))
                      if numerical_tolerance > 0 else 0)
    independent_points = int(len(np.unique(p, axis=0)))
    affine_rank_cap = max(0, min(3, independent_points - 1))
    effective_rank = min(numerical_rank, affine_rank_cap)
    relative_thickness = float(singular[2] / smax) if smax > 0 else 0.0
    # 二阶矩/协方差特征向量在该相对厚度以下达到双精度数值底噪；这不是传感器噪声假设。
    relative_thickness_floor = float(np.sqrt(max(n, 3) * eps))
    rms_thickness = float(singular[2] / np.sqrt(n))
    observed_thickness = float(dimensions[2])

    failure_reason = ""
    if effective_rank == 0:
        degeneracy_type, failure_reason = "coincident", "rank_deficient"
    elif effective_rank == 1:
        degeneracy_type, failure_reason = "collinear", "rank_deficient"
    elif effective_rank == 2:
        degeneracy_type, failure_reason = "coplanar", "rank_deficient"
    elif relative_thickness <= relative_thickness_floor:
        minor_ratio = float(singular[1] / smax)
        degeneracy_type = "collinear" if minor_ratio <= relative_thickness_floor else "coplanar"
        failure_reason = "thickness_below_numerical_floor"
    elif resolution is not None and observed_thickness <= resolution:
        if dimensions[0] <= resolution:
            degeneracy_type = "coincident"
        elif dimensions[1] <= resolution:
            degeneracy_type = "collinear"
        else:
            degeneracy_type = "coplanar"
        failure_reason = "thickness_below_measurement_resolution"
    else:
        degeneracy_type = "none"
    valid = not failure_reason
    if failure_reason == "thickness_below_numerical_floor":
        observability = "below_numerical_floor"
    elif failure_reason == "thickness_below_measurement_resolution":
        observability = "below_measurement_resolution"
    elif not valid:
        observability = "degenerate_rank"
    elif resolution is not None:
        observability = "above_measurement_resolution"
    else:
        observability = "above_numerical_floor"
    if resolution is not None:
        min_observable = float(resolution)
    else:
        min_observable = float(relative_thickness_floor * smax / np.sqrt(n))

    gaps = (values[:-1] - values[1:]) / np.maximum(values[:-1], np.finfo(float).tiny)
    reasons = ["axis_sign_ambiguity", "visible_samples_only"]
    if effective_rank < 3:
        reasons.append("rank_deficient")
    if independent_points < 4:
        reasons.append("affine_rank_limited_by_independent_points")
    if failure_reason == "thickness_below_numerical_floor":
        reasons.append("thickness_below_numerical_floor")
    if failure_reason == "thickness_below_measurement_resolution":
        reasons.append("thickness_below_measurement_resolution")
    for name, gap in zip(("axes_01", "axes_12"), gaps):
        if gap <= max(tol, 1e-12):
            reasons.append(name + "_eigenvalues_close")
    return dict(
        centroid_m=mean, covariance_m2=covariance, eigenvalues_m2=values,
        relative_gaps=gaps, rotation_matrix=R, quaternion_xyzw=rotmat_to_quat(R),
        obb_center_m=center, dimensions_m=dimensions, frame_id=frame_id,
        method="observed_pca_obb", rank=numerical_rank, valid=valid,
        failure_reason=failure_reason,
        orientation_ambiguous=True, ambiguity_reasons=reasons,
        continuous_ambiguity=bool(
            effective_rank < 2 or not valid or np.any(gaps <= max(tol, 1e-12))),
        numerical_rank=numerical_rank, effective_rank=effective_rank,
        independent_point_count=independent_points,
        relative_thickness=relative_thickness, rms_thickness_m=rms_thickness,
        relative_thickness_floor=relative_thickness_floor,
        degeneracy_type=degeneracy_type, geometry_reliable=bool(valid),
        measurement_resolution_m=resolution,
        min_observable_thickness_m=min_observable,
        thickness_observability=observability)
