"""Batch 1.1 数值验证取证脚本（不作为产品运行路径）。

输出 JSON 到 stdout，供 docs/integration_batches/batch1_1/logs/ 保存原始证据。
可选 SciPy / MuJoCo 未安装时对应字段标记 executed=false，不计为通过。
"""
import importlib.util
import json
from pathlib import Path
import sys
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from common.pointcloud.processing import (
    estimate_object_geometry_from_points as estimate,
    remove_outliers,
    segment_plane,
)
from tests.unit.test_pca_degeneracy import (
    box_points, slab_surface, rotation,
)
from tests.unit.test_robot_model_numeric import (
    MJCF_BASE_TRANSFORM, MJCF_MODEL, URDF_MODEL, mjcf_oracle, read_model,
    rotation_angle, urdf_oracle,
)
from common.kinematics.core_3d import compute_jacobian_6d, forward_kinematics_3d
from runtime.robot_models import load_mjcf, load_urdf


def scalar(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def pca_cases():
    rng = np.random.default_rng(1234)
    xy = rng.uniform(-1, 1, (400, 2))
    rng2 = np.random.default_rng(4321)
    xy2 = rng2.uniform(-1, 1, (400, 2))
    rng3 = np.random.default_rng(7)
    line = np.column_stack([np.linspace(-1, 1, 100), np.zeros(100), np.zeros(100)])
    sphere_n = 300
    i = np.arange(sphere_n) + .5
    phi = np.arccos(1 - 2 * i / sphere_n)
    theta = np.pi * (1 + 5 ** .5) * i
    sphere = np.column_stack([np.cos(theta) * np.sin(phi),
                              np.sin(theta) * np.sin(phi), np.cos(phi)])
    ang = np.arange(128) * 2 * np.pi / 128
    ring = np.column_stack([np.cos(ang), np.sin(ang)])
    cylinder = np.vstack([np.column_stack([ring, np.full(len(ang), -.5)]),
                          np.column_stack([ring, np.full(len(ang), .5)])])
    x, y = np.meshgrid(np.linspace(-1, 1, 10), np.linspace(-1, 1, 10))
    cases = [
        ("three_non_collinear", np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]), {}),
        ("exact_coplanar", np.column_stack([x.ravel(), y.ravel(), np.full(x.size, .5)]), {}),
        ("noisy_plane_1e-9", np.column_stack([xy, .5 + rng.normal(0, 1e-9, len(xy))]), {}),
        ("noisy_plane_1e-6_no_res", np.column_stack([xy2, .5 + rng2.normal(0, 1e-6, len(xy2))]), {}),
        ("noisy_plane_1e-6_res_1e-4", np.column_stack([xy2, .5 + rng2.normal(0, 1e-6, len(xy2))]),
         {"measurement_resolution_m": 1e-4}),
        ("exact_collinear", np.column_stack([np.linspace(-1, 1, 20),
                                            2 * np.linspace(-1, 1, 20),
                                            -np.linspace(-1, 1, 20)]), {}),
        ("perturbed_line_1e-9", line + rng3.normal(0, 1e-9, line.shape), {}),
        ("all_coincident", np.tile([1.5, -2., .3], (10, 1)), {}),
        ("normal_box", box_points([2., 3., 4.], center=[1., -2., .5]), {}),
        ("rotated_box", box_points([2., 3., 4.]) @ rotation([1., 2., 3.], .7).T + [7., -3., 2.], {}),
        ("thin_slab_no_res", slab_surface([1., 1., 1e-3]), {}),
        ("thin_slab_res_1e-4", slab_surface([1., 1., 1e-3]), {"measurement_resolution_m": 1e-4}),
        ("thin_slab_res_1e-2", slab_surface([1., 1., 1e-3]), {"measurement_resolution_m": 1e-2}),
        ("sphere", sphere, {}),
        ("cylinder", cylinder, {}),
        ("large_offset_box", box_points([.1, .05, .02]) + np.array([1e6, -2e6, .5e6]), {}),
        ("scaled_box_1e-3", box_points([2e-3, 3e-3, 4e-3]), {}),
        ("scaled_box_1e3", box_points([2e3, 3e3, 4e3]), {}),
    ]
    out = []
    for name, points, kwargs in cases:
        r = estimate(points, "map", **kwargs)
        out.append({
            "case": name, "input_points": int(len(points)),
            "kwargs": {k: scalar(v) for k, v in kwargs.items()},
            "valid": bool(r["valid"]), "rank": int(r["rank"]),
            "numerical_rank": int(r["numerical_rank"]),
            "effective_rank": int(r["effective_rank"]),
            "independent_point_count": int(r["independent_point_count"]),
            "relative_thickness": float(r["relative_thickness"]),
            "relative_thickness_floor": float(r["relative_thickness_floor"]),
            "rms_thickness_m": float(r["rms_thickness_m"]),
            "degeneracy_type": r["degeneracy_type"],
            "failure_reason": r["failure_reason"],
            "thickness_observability": r["thickness_observability"],
            "continuous_ambiguity": bool(r["continuous_ambiguity"]),
            "dimensions_m": [float(x) for x in r["dimensions_m"]],
            "centroid_m": [float(x) for x in r["centroid_m"]],
        })
    return out


def ransac_cases():
    rng = np.random.default_rng(11)
    def plane(n, seed):
        g = np.random.default_rng(seed)
        xy = g.uniform(-1, 1, (n, 2))
        return np.column_stack([xy, .2 * xy[:, 0] - .3 * xy[:, 1] + .5])
    expected_normal = np.array([-.2, .3, 1.]) / np.sqrt(1.13)
    expected_plane = np.r_[expected_normal, -.5 / np.sqrt(1.13)]
    out = []

    def record(name, p, **kwargs):
        r = segment_plane(p, "map", kwargs.pop("eps", 1e-5), **kwargs)
        row = {
            "case": name, "input_points": int(len(p)),
            "valid": bool(r["valid"]), "failure_reason": r["failure_reason"],
            "failure_detail": r["failure_detail"],
            "unique_point_count": int(r["unique_point_count"]),
            "duplicate_point_count": int(r["duplicate_point_count"]),
            "inlier_count": int(len(r["inlier_indices"])),
            "outlier_count": int(len(r["outlier_indices"])),
            "degenerate_sample_count": int(r["degenerate_sample_count"]),
            "rms_m": None if r["rms_m"] is None else float(r["rms_m"]),
        }
        if r["normal"] is not None:
            row["normal_abs_error"] = float(np.max(np.abs(r["normal"] - expected_normal)))
            row["plane_abs_error"] = float(np.max(np.abs(r["plane"] - expected_plane)))
        out.append(row)

    base = plane(9999, 11)
    record("single_duplicate_10000", np.vstack([base, base[0]]), seed=4)
    for rate, unique_n, dup_n in [(.10, 90, 10), (.50, 50, 50), (.90, 20, 180)]:
        b = plane(unique_n, 21 + unique_n)
        p = np.vstack([b, b[np.arange(dup_n) % len(b)]])
        record(f"duplicate_rate_{int(rate * 100)}", p, seed=6)
    record("all_coincident", np.tile([0., 0., 0.], (10, 1)), eps=1e-3)
    record("two_independent", np.vstack([np.zeros((3, 3)), np.tile([1., 0., 0.], (2, 1))]),
           eps=1e-3)
    record("three_non_collinear", np.array([[0., 0., 1.], [0., 1., 1.], [1., 0., 1.]]),
           eps=1e-3, seed=0)
    g = np.random.default_rng(5)
    xy = g.uniform(-1, 1, (80, 2))
    mixed = np.vstack([
        np.column_stack([xy, np.zeros(80)]),
        np.column_stack([np.full(15, 3.), np.full(15, 4.), np.linspace(1, 2, 15)]),
        np.column_stack([np.linspace(-2, 2, 10), np.full(10, -5.), np.full(10, 2.)])])
    r = segment_plane(mixed, "map", 1e-5, seed=12)
    out.append({"case": "mixed_collinear_plane", "input_points": int(len(mixed)),
                "valid": bool(r["valid"]), "failure_reason": r["failure_reason"],
                "failure_detail": r["failure_detail"],
                "unique_point_count": int(r["unique_point_count"]),
                "duplicate_point_count": int(r["duplicate_point_count"]),
                "inlier_count": int(len(r["inlier_indices"])),
                "outlier_count": int(len(r["outlier_indices"])),
                "degenerate_sample_count": int(r["degenerate_sample_count"]),
                "rms_m": float(r["rms_m"]),
                "expected_plane_z0_error": float(np.max(np.abs(r["plane"] - [0, 0, 1, 0])))})
    g = np.random.default_rng(8)
    xy = g.uniform(-1, 1, (30, 2))
    plane30 = np.column_stack([xy, np.zeros(30)])
    p = np.vstack([plane30, np.tile([0., 0., 5.], (500, 1))])
    r = segment_plane(p, "map", 1e-5, seed=3)
    out.append({"case": "duplicate_outlier_500", "input_points": int(len(p)),
                "valid": bool(r["valid"]), "failure_reason": r["failure_reason"],
                "failure_detail": r["failure_detail"],
                "unique_point_count": int(r["unique_point_count"]),
                "duplicate_point_count": int(r["duplicate_point_count"]),
                "inlier_count": int(len(r["inlier_indices"])),
                "outlier_count": int(len(r["outlier_indices"])),
                "degenerate_sample_count": int(r["degenerate_sample_count"]),
                "rms_m": float(r["rms_m"]),
                "expected_plane_z0_error": float(np.max(np.abs(r["plane"] - [0, 0, 1, 0])))})
    return out


def scipy_validation():
    if importlib.util.find_spec("scipy") is None:
        return {"executed": False, "reason": "scipy not installed in this environment"}
    from scipy.spatial import cKDTree  # noqa: F401  (record import availability)
    from tests.unit.test_scipy_backend import brute_force_means
    rows = []
    rng = np.random.default_rng(2024)
    for n in (100, 1000, 10000):
        p = rng.normal(size=(n, 3))
        timings = {}
        peaks = {}
        results = {}
        for backend in ("numpy", "scipy"):
            tracemalloc.start()
            start = time.perf_counter()
            result = remove_outliers(p, "map", k=8, std_ratio=1., backend=backend)
            elapsed = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            timings[backend] = elapsed
            peaks[backend] = peak
            results[backend] = result
        a, b = results["numpy"], results["scipy"]
        ref = brute_force_means(p, 8, rows=[0, n // 2, n - 1])
        rows.append({
            "n": n, "k": 8,
            "numpy_time_s": timings["numpy"], "scipy_time_s": timings["scipy"],
            "numpy_peak_bytes": peaks["numpy"], "scipy_peak_bytes": peaks["scipy"],
            "max_abs_mean_distance_diff": float(np.max(np.abs(
                a["mean_distances_m"] - b["mean_distances_m"]))),
            "threshold_abs_diff": float(abs(a["threshold_m"] - b["threshold_m"])),
            "retained_count_equal": bool(np.array_equal(a["indices"], b["indices"])),
            "valid_mask_equal": bool(np.array_equal(a["valid_mask"], b["valid_mask"])),
            "points_equal": bool(np.array_equal(a["points"], b["points"])),
            "retained_count": int(len(a["indices"])),
            "brute_force_max_error": float(max(
                max(abs(a["mean_distances_m"][i] - ref[i]),
                    abs(b["mean_distances_m"][i] - ref[i])) for i in ref)),
        })
    base = rng.normal(size=(150, 3))
    duplicated = np.vstack([base, np.repeat(base[:30], 5, axis=0)])
    grid = np.array([[x, y, z] for x in range(5) for y in range(5) for z in range(4)],
                    dtype=float)
    edge = []
    for name, p, k in (("duplicated", duplicated, 8), ("grid_equidistant", grid, 6),
                       ("all_coincident", np.tile([.25, -.5, 1.], (12, 1)), 5)):
        a = remove_outliers(p, "map", k=k, std_ratio=1., backend="numpy")
        b = remove_outliers(p, "map", k=k, std_ratio=1., backend="scipy")
        edge.append({
            "case": name,
            "max_abs_mean_distance_diff": float(np.max(np.abs(
                a["mean_distances_m"] - b["mean_distances_m"]))),
            "threshold_abs_diff": float(abs(a["threshold_m"] - b["threshold_m"])),
            "indices_equal": bool(np.array_equal(a["indices"], b["indices"])),
            "valid_mask_equal": bool(np.array_equal(a["valid_mask"], b["valid_mask"])),
            "points_equal": bool(np.array_equal(a["points"], b["points"])),
        })
    threshold_case = np.array([[0., 0., 0.], [0., 0., 0.], [.1, 0., 0.], [.3, .1, 0.],
                               [1., 2., 0.], [5., 0., 1.], [10., 2., 3.], [20., 0., .5]])
    base_res = remove_outliers(threshold_case, "map", k=2, std_ratio=0., backend="numpy")
    means = base_res["mean_distances_m"]
    mu, sigma = float(means.mean()), float(means.std())
    j = int(np.argmax(means))
    ratio = (float(means[j]) - mu) / sigma
    near = {}
    for label, value in (("exact_threshold", ratio), ("below_by_1e-6", ratio - 1e-6),
                         ("above_by_1e-6", ratio + 1e-6)):
        a = remove_outliers(threshold_case, "map", k=2, std_ratio=value, backend="numpy")
        b = remove_outliers(threshold_case, "map", k=2, std_ratio=value, backend="scipy")
        near[label] = {
            "ratio": value, "point_index": j,
            "numpy_included": j in set(a["indices"].tolist()),
            "scipy_included": j in set(b["indices"].tolist()),
            "threshold_abs_diff": float(abs(a["threshold_m"] - b["threshold_m"])),
            "out_of_threshold_point_distance_minus_threshold": float(
                abs(a["mean_distances_m"][j]) - a["threshold_m"]),
        }
    return {"executed": True, "sizes": rows, "edge_cases": edge,
            "near_threshold": near}


def urdf_validation():
    model = read_model(URDF_MODEL, load_urdf, "base", "tool")
    configs = [[0., 0.], [.4, -.1], [-1.1, .33], [1.4, -.2], [.77, .12]]
    pos_errors, rot_errors, jac_errors = [], [], []
    for q in configs:
        qv = np.asarray(q)
        actual = forward_kinematics_3d(qv, model).end_effector_pose.to_transform_matrix()
        expected = urdf_oracle(qv)
        pos_errors.append(float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])))
        rot_errors.append(rotation_angle(expected[:3, :3], actual[:3, :3]))
        T = actual
        J = np.zeros((6, 2))
        for i, dq in enumerate(1e-6 * np.eye(2)):
            Tp = urdf_oracle(qv + dq)
            Tm = urdf_oracle(qv - dq)
            dT = (Tp - Tm) / 2e-6
            skew = dT[:3, :3] @ T[:3, :3].T
            J[:3, i] = dT[:3, 3]
            J[3:, i] = [skew[2, 1], skew[0, 2], skew[1, 0]]
        jac_errors.append(float(np.max(np.abs(
            compute_jacobian_6d(qv, model)["jacobian"] - J))))
    return {"executed": True, "configs": configs,
            "max_position_error": max(pos_errors),
            "mean_position_error": float(np.mean(pos_errors)),
            "max_rotation_error": max(rot_errors),
            "max_jacobian_fd_error": max(jac_errors)}


def mjcf_independent_validation():
    models = [
        ("degree_default_base_relative", MJCF_MODEL, "base", "tool"),
        ("degree_world_base", MJCF_MODEL, "world", "tool"),
    ]
    result = {}
    for name, xml, base, tip in models:
        model = read_model(xml, load_mjcf, base, tip)
        configs = [[0., 0.], [.5, .1], [-1.2, -.15], [1.3, .25]]
        pos_errors, rot_errors, jac_errors = [], [], []
        for q in configs:
            qv = np.asarray(q, dtype=float)
            actual = forward_kinematics_3d(qv, model).end_effector_pose.to_transform_matrix()
            if base == "world":
                expected = mjcf_oracle(qv)
            else:
                # 基座相对参考：先取 world 系 oracle 再左乘 T_base^-1。
                expected = np.linalg.inv(MJCF_BASE_TRANSFORM) @ mjcf_oracle(qv)
            pos_errors.append(float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])))
            rot_errors.append(rotation_angle(expected[:3, :3], actual[:3, :3]))
            T = actual
            Jfd = np.zeros((6, 2))
            for i, dq in enumerate(1e-6 * np.eye(2)):
                Tp = forward_kinematics_3d(qv + dq, model).end_effector_pose.to_transform_matrix()
                Tm = forward_kinematics_3d(qv - dq, model).end_effector_pose.to_transform_matrix()
                dT = (Tp - Tm) / 2e-6
                skew = dT[:3, :3] @ T[:3, :3].T
                Jfd[:3, i] = dT[:3, 3]
                Jfd[3:, i] = [skew[2, 1], skew[0, 2], skew[1, 0]]
            jac_errors.append(float(np.max(np.abs(
                compute_jacobian_6d(qv, model)["jacobian"] - Jfd))))
        result[name] = {
            "max_position_error": max(pos_errors),
            "mean_position_error": float(np.mean(pos_errors)),
            "max_rotation_error": max(rot_errors),
            "max_jacobian_fd_error": max(jac_errors),
        }
    return {"executed": True, "models": result}


def mujoco_validation():
    if importlib.util.find_spec("mujoco") is None:
        return {"executed": False, "reason": "mujoco not installed in this environment"}
    from tests.integration.test_mjcf_mujoco_oracle import (
        DEGREE_MODEL, EXPLICIT_DEGREE_MODEL, RADIAN_MODEL, MjcfMuJoCoOracleTests,
    )
    tester = MjcfMuJoCoOracleTests()
    models = [
        ("degree_default_nested_nonunit_base", DEGREE_MODEL, "base", "tool"),
        ("degree_world_base", DEGREE_MODEL, "world", "tool"),
        ("radian_axisangle_quat", RADIAN_MODEL, "base", "tool"),
        ("explicit_degree_zyx_eulerseq", EXPLICIT_DEGREE_MODEL, "base", "tool"),
    ]
    out = {}
    for name, xml, base, tip in models:
        stats = tester._compare_model(xml, base, tip)
        stats = {k: (float(v) if v is not None else None) for k, v in stats.items()}
        stats["configs"] = 5
        out[name] = stats
    return {"executed": True, "models": out}


def main():
    report = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pca": pca_cases(),
        "ransac": ransac_cases(),
        "scipy": scipy_validation(),
        "urdf": urdf_validation(),
        "mjcf_independent": mjcf_independent_validation(),
        "mujoco": mujoco_validation(),
    }
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()