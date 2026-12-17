"""Perception contracts over pure NumPy geometry kernels."""
import math

import numpy as np
from core import (BaseSkill, ImplementationType, SkillCategory, SkillLevel, SkillMetadata,
                  SkillParameter, ValidationError, VerificationInfo, quat_to_rotmat)
from common.geometry.camera import project_points, unproject_pixels
from common.pointcloud import processing as pc


def _arg(key, kind, desc, unit=None, *default):
    return SkillParameter(key, kind, required=not default, description=desc, semantic=desc,
                          unit=unit, default=default[0] if default else None)


_POINTS = _arg("points", "np.ndarray", "N×3 观测点，点云算法要求有限值", "m")
_FRAME = _arg("frame_id", "str", "非空点云参考系")
_RESOLUTION = SkillParameter(
    "measurement_resolution_m", "float", required=False, default=None, allows_none=True,
    description="可选传感器或测量分辨率（米），用于判断最小可分辨厚度；未提供时不假设真实噪声水平",
    semantic="可选传感器或测量分辨率（米），用于判断最小可分辨厚度；未提供时不假设真实噪声水平",
    unit="m")
_CAMERA = (_arg("camera_intrinsics", "dict", "fx/fy/cx/cy，选填成对 width/height", "px"),
           _arg("camera_pose", "Pose", "T_target_camera，frame_id 是目标系，四元数 xyzw"))
_MAP = {"indices": ("np.ndarray", "有效行在原始输入中的零基索引"),
        "valid_mask": ("np.ndarray", "按原始顺序的 N 个布尔值")}
_SUBSET = {**_MAP, "points": ("np.ndarray", "保留的输入坐标，按索引顺序排列")}
_K = dict(fx=100., fy=100., cx=50., cy=50., width=100, height=100)
_CAM_EX = dict(camera_intrinsics=_K, camera_pose={"$type": "Pose", "position": [0, 0, 0],
                                                "orientation": [0, 0, 0, 1], "frame_id": "base"})
_CLOUD_EX = dict(points=[[0, 0, 0], [0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.03]], frame_id="base")
_PLANE_FAILURE_DETAILS = {
    "insufficient_points": ("fewer_than_three_points",),
    "duplicate_points": ("all_points_coincident", "insufficient_unique_points"),
    "collinear_points": ("all_unique_points_collinear",),
    "no_consensus": ("no_non_degenerate_sample",),
    "degenerate_consensus": ("inliers_collinear", "final_unique_inliers_collinear"),
}
_GEOMETRY_FAILURES = ("", "rank_deficient", "thickness_below_numerical_floor",
                      "thickness_below_measurement_resolution")
_GEOMETRY_DEGENERACIES = ("none", "coincident", "collinear", "coplanar")
_GEOMETRY_OBSERVABILITY = (
    "below_numerical_floor", "below_measurement_resolution", "degenerate_rank",
    "above_measurement_resolution", "above_numerical_floor")
_FLOAT_EPS = float(np.finfo(float).eps)


def _is_bool(value):
    return isinstance(value, (bool, np.bool_))


def _is_integer(value):
    return isinstance(value, (int, np.integer)) and not _is_bool(value)


def _nonneg_integer(value):
    return _is_integer(value) and int(value) >= 0


def _positive_integer(value):
    return _is_integer(value) and int(value) >= 1


def _finite_real(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not _is_bool(value) and bool(np.isfinite(value)))


def _finite_nonneg_real(value):
    return _finite_real(value) and float(value) >= 0


def _finite_positive_real(value):
    return _finite_real(value) and float(value) > 0


def _index_array(value):
    return (isinstance(value, np.ndarray) and value.ndim == 1
            and np.issubdtype(value.dtype, np.integer))


def _metadata(func, description, args, outputs, formula, scope, criteria, example,
              expected, units, camera=False):
    frame = ("camera_pose 为 T_target_camera，光学系 +Z 朝前。frame_id 为目标系"
             if camera else "同一 frame_id 下的米制坐标，结果沿用输入参考系")
    fields = {**outputs, "frame_id": ("str", frame)}
    return SkillMetadata(
        skill_id="perception." + func.__name__,
        name=func.__name__.replace("_", " ").title(), description=description,
        category=SkillCategory.PERCEPTION, level=SkillLevel.L2,
        implementation_type=ImplementationType.FUNCTION,
        inputs={a.name: a.type_name for a in args if a.required}, parameter_specs=args,
        outputs={k: spec[0] for k, spec in fields.items()},
        output_semantics={k: spec[1] for k, spec in fields.items()},
        frame_requirement=frame, units={**{a.name: a.unit for a in args if a.unit}, **units},
        preconditions=(frame,), scope=scope, algorithm=description + "。" + formula,
        math_formula=formula, unsupported_conditions=(scope, "不采集传感器数据或推断物体语义"),
        success_criteria=(criteria,), exceptions=("VALIDATION_ERROR 输入形状、数值或坐标系不符合契约",),
        tags=("geometry", "camera" if camera else "pointcloud", func.__name__),
        examples=({"inputs": example, "outputs": expected},))


class _GeometrySkill(BaseSkill):
    def validate(self, inputs, context=None):
        super().validate(inputs, context)
        if set(inputs) - {p.name for p in self.metadata.parameter_specs}:
            raise ValidationError("未声明的几何技能参数")

    def execute(self, inputs, context):
        return self.kernel(**inputs)

    def verify(self, result, context=None):
        checks = {"frame": bool(result["frame_id"].strip()),
                  "contract": set(result) == set(self.metadata.outputs),
                  "finite": all(np.isfinite(v).all() for v in result.values()
                                if isinstance(v, (np.ndarray, float)))}
        if "valid_mask" in result:
            checks["indices"] = np.array_equal(np.flatnonzero(result["valid_mask"]), result["indices"])
            key = "pixels" if "pixels" in result else "points"
            checks["alignment"] = len(result[key]) == len(result["indices"])
        checks["geometry"] = bool(self.check(result))
        return VerificationInfo(True, {k: bool(v) for k, v in checks.items()})


class ProjectPointsSkill(_GeometrySkill):
    kernel = staticmethod(project_points)

    @classmethod
    def build_metadata(cls):
        return _metadata(cls.kernel, "把目标参考系中的点或点集投影成有效像素和光轴深度",
                         (_POINTS, _FRAME, *_CAMERA),
                         {**_MAP, "pixels": ("np.ndarray", "M×2 有效像素 uv"),
                          "depth_m": ("np.ndarray", "对应的正光轴深度")},
                         "p_c=inv(T_target_camera) p_t, uv=(fx X/Z+cx, fy Y/Z+cy)",
                         "无畸变针孔，给出宽高才裁剪，单点可用 (3,)；无效行只留掩码和索引关系",
                         "深度为正、像素有限、原始索引与掩码一致",
                         dict(_CAM_EX, points=[[0, 0, 1]], frame_id="base"),
                         dict(pixels=[[50, 50]], indices=[0], depth_m=[1]),
                         {"pixels": "px", "depth_m": "m"}, True)

    def check(self, r):
        return (r["pixels"].ndim == 2 and r["pixels"].shape == (len(r["depth_m"]), 2)
                and r["depth_m"].ndim == 1 and len(r["depth_m"]) == len(r["indices"])
                and np.all(np.isfinite(r["pixels"]))
                and np.all(r["depth_m"] > 0))


class UnprojectPixelsSkill(_GeometrySkill):
    kernel = staticmethod(unproject_pixels)

    @classmethod
    def build_metadata(cls):
        return _metadata(cls.kernel, "批量反投影像素和深度并变换到相机父坐标系",
                         (_arg("pixels", "np.ndarray", "N×2 像素 uv", "px"),
                          _arg("depth_m", "np.ndarray", "N 个光轴深度", "m"), *_CAMERA),
                         {**_MAP, "points": ("np.ndarray", "M×3 目标系有效点")},
                         "p_t=T_target_camera [(u-cx)Z/fx,(v-cy)Z/fy,Z,1]",
                         "无畸变针孔，深度非正或越界时按输入行标无效，边界需提供宽高",
                         "输出有限且与原像素索引对齐",
                         dict(_CAM_EX, pixels=[[60, 50]], depth_m=[1]),
                         dict(points=[[0.1, 0, 1]], indices=[0]), {"points": "m"}, True)

    def check(self, r):
        return r["points"].shape == (len(r["indices"]), 3)


class VoxelDownsampleSkill(_GeometrySkill):
    kernel = staticmethod(pc.voxel_downsample)

    @classmethod
    def build_metadata(cls):
        return _metadata(cls.kernel, "按固定网格分组并用各体素内点的质心降采样",
                         (_POINTS, _FRAME, _arg("voxel_size_m", "float", "正体素边长", "m")),
                         {"points": ("np.ndarray", "M×3 体素质心"),
                          "voxel_keys": ("np.ndarray", "字典序体素整数坐标"),
                          "counts": ("np.ndarray", "每个体素的点数"),
                          "point_to_voxel": ("np.ndarray", "输入行到输出行的映射")},
                         "i=floor(p/s), c_i=sum(p_i)/n_i",
                         "等边网格，原点固定，不支持非有限输入",
                         "映射计数与体素一致，质心位于对应体素",
                         dict(_CLOUD_EX, voxel_size_m=0.1), dict(counts=[4]),
                         {"points": "m"})

    def execute(self, inputs, context):
        r = super().execute(inputs, context)
        diff = r["points"] / inputs["voxel_size_m"] - r["voxel_keys"]
        if not np.all((diff >= -1e-8) & (diff <= 1+1e-8)):
            raise ValidationError("质心超出对应体素")
        return r

    def check(self, r):
        return (len(r["points"]) == len(r["counts"]) == len(r["voxel_keys"]) and
                np.array_equal(np.bincount(r["point_to_voxel"]), r["counts"]))


class PassThroughFilterSkill(_GeometrySkill):
    kernel = staticmethod(pc.pass_through_filter)

    @classmethod
    def build_metadata(cls):
        return _metadata(cls.kernel, "沿指定坐标轴进行闭区间直通滤波",
                         (_POINTS, _FRAME, _arg("axis", "str", "x、y 或 z"),
                          _arg("minimum_m", "float", "闭区间下界", "m"),
                          _arg("maximum_m", "float", "闭区间上界", "m")), _SUBSET,
                         "minimum_m ≤ p[axis] ≤ maximum_m", "单轴直通，允许空结果",
                         "保留坐标在闭区间内且对应原始行",
                         dict(_CLOUD_EX, axis="x", minimum_m=0.01, maximum_m=1.),
                         dict(indices=[1]), {"points": "m"})

    def execute(self, inputs, context):
        r = super().execute(inputs, context)
        v = r["points"][:, "xyz".index(inputs["axis"])]
        if np.any((v < inputs["minimum_m"]) | (v > inputs["maximum_m"])):
            raise ValidationError("滤波结果越界")
        return r

    def check(self, r):
        return r["points"].shape == (len(r["indices"]), 3)


class RemoveOutliersSkill(_GeometrySkill):
    kernel = staticmethod(pc.remove_outliers)

    @classmethod
    def build_metadata(cls):
        return _metadata(cls.kernel, "按排除自身后的 k 近邻平均距离做统计离群点剔除",
                         (_POINTS, _FRAME, _arg("k", "int", "近邻数 1 至 N−1", None, 8),
                          _arg("std_ratio", "float", "非负标准差倍数", None, 1.),
                          _arg("backend", "str", "numpy 分块或可选 scipy 树", None, "numpy")),
                         {**_SUBSET, "mean_distances_m": ("np.ndarray", "各输入点的平均近邻距离"),
                          "threshold_m": ("float", "保留点的距离上限"),
                          "backend": ("str", "实际近邻后端")},
                         "mean_d ≤ μ + std_ratio σ", "默认分块精确穷举时间 O(N²)，scipy 为可选依赖",
                         "距离非负且保留掩码符合统计阈值",
                         dict(_CLOUD_EX, k=1), dict(indices=[0, 1, 2]),
                         {"threshold_m": "m", "mean_distances_m": "m"})

    def check(self, r):
        d = r["mean_distances_m"]
        return np.all(d >= 0) and np.array_equal(d <= r["threshold_m"], r["valid_mask"])


class SegmentPlaneSkill(_GeometrySkill):
    kernel = staticmethod(pc.segment_plane)

    @classmethod
    def build_metadata(cls):
        return _metadata(cls.kernel, "按显式种子在去重后的唯一点集中采样三点拟合平面，取最大共识集后用 SVD 重拟合",
                         (_POINTS, _FRAME, _arg("distance_threshold_m", "float", "正内点阈值", "m"),
                          _arg("iterations", "int", "正采样轮数", None, 128),
                          _arg("seed", "int", "非负种子", None, 0)),
                         {"plane": ("np.ndarray", "单位法向和偏置 [a,b,c,d]，无解为 null"),
                          "normal": ("np.ndarray", "单位法向，无语义朝向，无解为 null"),
                          "inlier_indices": ("np.ndarray", "内点原始索引，对应原始输入行"),
                          "outlier_indices": ("np.ndarray", "其余输入索引，对应原始输入行"),
                          "rms_m": ("float", "原始内点的均方根残差，无解为 null"),
                          "valid": ("bool", "是否有可用拟合"),
                          "failure_reason": ("str", "无效原因，成功时为空；duplicate_points 表示独立点不足或全重合"),
                          "failure_detail": ("str", "细分失败原因（如 all_points_coincident、insufficient_unique_points），成功时为空"),
                          "unique_point_count": ("int", "去重后的独立点数"),
                          "duplicate_point_count": ("int", "重复点数量 N - 独立点数"),
                          "degenerate_sample_count": ("int", "RANSAC 中被跳过的退化三点采样次数")},
                         "|n·p+d| ≤ distance_threshold_m, ||n||=1",
                         "允许部分重复点：在唯一点集上采样、评分和 SVD 重拟合，避免重复加权偏置；残差掩码作用于全部原始点并映射回原始索引。全部点重合、独立点不足、唯一独立点共线或不足三点返回 valid=false。最大平面没有桌面语义",
                         "有效拟合要求单位法向、原始内外索引完整互补和残差达标。无解必须检查 valid=false",
                         dict(points=[[0, 0, 1], [0, 1, 1], [1, 0, 1]], frame_id="base",
                              distance_threshold_m=.001), dict(valid=True, plane=[0, 0, 1, -1]),
                         {"rms_m": "m", "plane.d": "m"})

    def execute(self, inputs, context):
        r = super().execute(inputs, context)
        if r["valid"]:
            d = np.abs(inputs["points"] @ r["normal"] + r["plane"][3])
            if not np.array_equal(np.flatnonzero(d <= inputs["distance_threshold_m"]), r["inlier_indices"]):
                raise ValidationError("平面内点不满足距离阈值")
        return r

    def check(self, r):
        try:
            return self._check(r)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, ValidationError):
            return False

    def _check(self, r):
        if not _is_bool(r["valid"]):
            return False
        unique = r["unique_point_count"]
        duplicate = r["duplicate_point_count"]
        degenerate_samples = r["degenerate_sample_count"]
        if not (_nonneg_integer(unique) and _nonneg_integer(duplicate)
                and _nonneg_integer(degenerate_samples)):
            return False
        unique, duplicate = int(unique), int(duplicate)
        inl, out = r["inlier_indices"], r["outlier_indices"]
        if not (_index_array(inl) and _index_array(out)):
            return False
        total = len(inl) + len(out)
        if unique + duplicate != total:
            return False
        # 完整、互斥、无重复且都对应原始行 0..N-1。
        idx = np.concatenate([inl, out])
        if not np.array_equal(np.sort(idx), np.arange(total)):
            return False

        if r["valid"]:
            if r["failure_reason"] != "" or r["failure_detail"] != "":
                return False
            normal, plane, rms = r["normal"], r["plane"], r["rms_m"]
            if not (isinstance(normal, np.ndarray) and normal.shape == (3,)
                    and np.isfinite(normal).all()):
                return False
            if not (isinstance(plane, np.ndarray) and plane.shape == (4,)
                    and np.isfinite(plane).all()):
                return False
            if not _finite_nonneg_real(rms):
                return False
            if not np.isclose(np.linalg.norm(normal), 1., atol=1e-9, rtol=1e-9):
                return False
            if not np.allclose(plane[:3], normal, atol=1e-12, rtol=0):
                return False
            return len(inl) >= 3 and unique >= 3

        reason, detail = r["failure_reason"], r["failure_detail"]
        if not (isinstance(reason, str) and isinstance(detail, str)):
            return False
        if reason not in _PLANE_FAILURE_DETAILS or detail not in _PLANE_FAILURE_DETAILS[reason]:
            return False
        if not (r["plane"] is None and r["normal"] is None and r["rms_m"] is None):
            return False
        if len(inl) != 0 or not np.array_equal(out, np.arange(len(out))):
            return False
        if reason == "insufficient_points":
            return (total < 3 and degenerate_samples == 0
                    and ((total == 0 and unique == 0)
                         or (total > 0 and 1 <= unique <= total)))
        if reason == "duplicate_points":
            if total < 3 or degenerate_samples != 0:
                return False
            if detail == "all_points_coincident":
                return unique == 1
            return unique == 2
        if reason == "collinear_points":
            return unique >= 3 and total >= 3 and degenerate_samples == 0
        if reason == "no_consensus":
            return unique >= 3 and total >= 3
        if reason == "degenerate_consensus":
            return unique >= 3 and total >= 3
        return False


class EstimateObjectGeometryFromPointsSkill(_GeometrySkill):
    kernel = staticmethod(pc.estimate_object_geometry_from_points)

    @classmethod
    def build_metadata(cls):
        return _metadata(cls.kernel, "对已分离的可见点云用 PCA 估计有向包围盒，区分数值秩、几何退化、可观测厚度与姿态歧义",
                         (_POINTS, _FRAME,
                          _arg("ambiguity_ratio", "float", "相邻特征值相对间距阈值 [0,1)", None, .05),
                          _RESOLUTION),
                         {"centroid_m": ("np.ndarray", "观测点质心"),
                          "obb_center_m": ("np.ndarray", "观测包围盒中心"),
                          "dimensions_m": ("np.ndarray", "沿 PCA 轴的全边长"),
                          "covariance_m2": ("np.ndarray", "总体协方差"),
                          "eigenvalues_m2": ("np.ndarray", "降序主方差"),
                          "relative_gaps": ("np.ndarray", "两对相邻特征值的相对间距"),
                          "rank": ("int", "去中心后数值矩阵秩（保留旧字段语义）"),
                          "rotation_matrix": ("np.ndarray", "从候选局部轴到观测系的右手矩阵"),
                          "quaternion_xyzw": ("np.ndarray", "同一候选旋转的 xyzw 表示"),
                          "valid": ("bool", "是否支持可分辨三维包围盒：有效秩为3且无几何退化，非完整物体位姿置信度"),
                          "failure_reason": ("str", "无效原因：rank_deficient、thickness_below_numerical_floor 或 thickness_below_measurement_resolution"),
                          "method": ("str", "观测 PCA 包围盒"),
                          "orientation_ambiguous": ("bool", "主轴正负始终有歧义"),
                          "continuous_ambiguity": ("bool", "轴退化或近等特征值"),
                          "ambiguity_reasons": ("list", "歧义与局限原因"),
                          "numerical_rank": ("int", "去中心坐标 SVD 的数值秩（浮点精度容差）"),
                          "effective_rank": ("int", "数值秩与独立点仿射秩上限 min(3, N_unique-1) 的较小值"),
                          "independent_point_count": ("int", "精确去重后的独立点数"),
                          "relative_thickness": ("float", "最小与最大奇异值之比 s3/s1，与平移和尺度无关"),
                          "rms_thickness_m": ("float", "最小轴方向均方根厚度 s3/sqrt(N)，单位 m"),
                          "relative_thickness_floor": ("float", "双精度二阶矩数值厚度底噪 sqrt(max(N,3)*eps)"),
                          "degeneracy_type": ("str", "退化类型：none、coincident、collinear 或 coplanar"),
                          "geometry_reliable": ("bool", "观测是否支持可靠三维几何；与 valid 一致，姿态歧义另行报告"),
                          "measurement_resolution_m": ("float", "采用的测量分辨率（m）；未提供为 null"),
                          "min_observable_thickness_m": ("float", "判定可分辨厚度所用最小厚度尺度（m）"),
                          "thickness_observability": ("str", "厚度可观测性：below_numerical_floor、below_measurement_resolution、degenerate_rank、above_measurement_resolution 或 above_numerical_floor")},
                         "C=XᵀX/N, s=svd(X), rank=#(s_i>max(N,3)*eps*s1), p_box=mean+R(local_min+local_max)/2",
                         "仅包围可见点，不能推断物体真实中心、唯一 6D 位姿或抓取方向；薄片仅在厚度超过数值底噪或给定测量分辨率时有效，未提供分辨率时不假设传感器噪声",
                         "右手正交、包含输入点，有效秩为3且无几何退化才返回 valid=true",
                         _CLOUD_EX, dict(valid=True, method="observed_pca_obb"),
                         {"centroid_m": "m", "obb_center_m": "m", "dimensions_m": "m",
                          "covariance_m2": "m²", "eigenvalues_m2": "m²",
                          "rms_thickness_m": "m", "min_observable_thickness_m": "m"})

    def execute(self, inputs, context):
        r = super().execute(inputs, context)
        local = (inputs["points"] - r["obb_center_m"]) @ r["rotation_matrix"]
        if not np.all(np.abs(local) <= r["dimensions_m"] / 2 + 1e-9):
            raise ValidationError("观测包围盒没有包含全部输入点")
        return r

    def check(self, r):
        try:
            return self._check(r)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, ValidationError):
            return False

    def _check(self, r):
        valid, reliable = r["valid"], r["geometry_reliable"]
        if not (_is_bool(valid) and _is_bool(reliable)):
            return False
        valid, reliable = bool(valid), bool(reliable)
        if reliable != valid:
            return False
        if not (_is_bool(r["orientation_ambiguous"]) and bool(r["orientation_ambiguous"])):
            return False

        rank, num_rank, eff_rank = r["rank"], r["numerical_rank"], r["effective_rank"]
        independent = r["independent_point_count"]
        if not (_nonneg_integer(rank) and _nonneg_integer(num_rank)
                and _nonneg_integer(eff_rank) and _positive_integer(independent)):
            return False
        rank, num_rank, eff_rank, independent = (
            int(rank), int(num_rank), int(eff_rank), int(independent))
        if rank != num_rank or num_rank > 3 or eff_rank > 3:
            return False
        if eff_rank != min(num_rank, min(3, independent - 1)):
            return False

        rel, floor = r["relative_thickness"], r["relative_thickness_floor"]
        rms = r["rms_thickness_m"]
        min_observable = r["min_observable_thickness_m"]
        if not (_finite_nonneg_real(rel) and _finite_real(floor)
                and _finite_nonneg_real(rms) and _finite_nonneg_real(min_observable)):
            return False
        rel, floor, rms = float(rel), float(floor), float(rms)
        if not (0. <= rel <= 1. + 1e-12) or not (0. < floor < 1.):
            return False
        if rel > 0. and not rms > 0.:
            return False

        resolution = r["measurement_resolution_m"]
        if resolution is not None:
            if not _finite_positive_real(resolution):
                return False
            resolution = float(resolution)
            if not math.isclose(float(min_observable), resolution, rel_tol=1e-12, abs_tol=0.):
                return False
        else:
            # 无分辨率时 min_observable = floor·s1/√N，rms = rel·s1/√N，
            # 因此交叉乘积恒等；同时 rel>0 必然 rms>0 且 min_observable>0。
            if not math.isclose(rms * floor, rel * float(min_observable),
                                rel_tol=1e-9, abs_tol=0.):
                return False
            if rms > 0. and not float(min_observable) > 0.:
                return False

        dims = r["dimensions_m"]
        if not (isinstance(dims, np.ndarray) and dims.shape == (3,)
                and np.isfinite(dims).all() and np.all(dims >= 0)):
            return False
        observed = float(dims[2])
        covariance = r["covariance_m2"]
        eigenvalues = r["eigenvalues_m2"]
        if not (isinstance(covariance, np.ndarray) and covariance.shape == (3, 3)
                and np.isfinite(covariance).all()):
            return False
        if not (isinstance(eigenvalues, np.ndarray) and eigenvalues.shape == (3,)
                and np.isfinite(eigenvalues).all() and np.all(eigenvalues >= 0)):
            return False
        if not math.isclose(float(np.trace(covariance)), float(np.sum(eigenvalues)),
                            rel_tol=1e-9, abs_tol=0.):
            return False
        # 特征值必须按 λ1 >= λ2 >= λ3 降序；仅允许相邻量级上的双精度舍入。
        for higher, lower in ((eigenvalues[0], eigenvalues[1]),
                              (eigenvalues[1], eigenvalues[2])):
            eig_tol = 128.0 * _FLOAT_EPS * max(abs(float(higher)), abs(float(lower)))
            if float(lower) > float(higher) + eig_tol:
                return False

        centroid = r["centroid_m"]
        if not (isinstance(centroid, np.ndarray) and centroid.shape == (3,)
                and np.isfinite(centroid).all()):
            return False
        # 最小轴上的均方根厚度是投影标准差，任意分布在跨度 d 上满足
        # RMS ≤ d/2（Popoviciu 方差上界）。绝对容差按点云整体几何尺度
        # （包围盒尺度、质心偏移与协方差迹的平方根）和双精度机器精度推导，
        # 避免使用接近零的厚度自身作为容差尺度，同时保留相对容差 1e-9。
        spatial_scale = max(
            float(np.max(dims)), float(np.linalg.norm(centroid)),
            math.sqrt(max(float(np.trace(covariance)), 0.0)))
        if not np.isfinite(spatial_scale):
            return False
        half_thickness = observed / 2.0
        rms_bound_tol = (1e-9 * max(half_thickness, rms)
                         + 128.0 * _FLOAT_EPS * spatial_scale)
        if rms > half_thickness + rms_bound_tol:
            return False

        R, q = r["rotation_matrix"], r["quaternion_xyzw"]
        if not (isinstance(R, np.ndarray) and R.shape == (3, 3)
                and np.isfinite(R).all()):
            return False
        if not (isinstance(q, np.ndarray) and q.shape == (4,)
                and np.isfinite(q).all()
                and np.isclose(np.linalg.norm(q), 1., atol=1e-9, rtol=1e-9)):
            return False
        if not (np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
                and np.allclose(R, quat_to_rotmat(q))):
            return False

        reason, degeneracy, observability = (
            r["failure_reason"], r["degeneracy_type"], r["thickness_observability"])
        if not (isinstance(reason, str) and isinstance(degeneracy, str)
                and isinstance(observability, str)):
            return False
        if reason not in _GEOMETRY_FAILURES or degeneracy not in _GEOMETRY_DEGENERACIES:
            return False
        if observability not in _GEOMETRY_OBSERVABILITY:
            return False

        if valid:
            if eff_rank != 3 or degeneracy != "none" or reason != "":
                return False
            if not np.all(dims > 0.):
                return False
            if not (rel > floor):
                return False
            if resolution is not None and not (observed > resolution):
                return False
            expected_obs = ("above_measurement_resolution" if resolution is not None
                            else "above_numerical_floor")
            return observability == expected_obs and independent >= 1

        if reason == "" or degeneracy == "none":
            return False
        if reason == "rank_deficient":
            if eff_rank not in (0, 1, 2):
                return False
            expected_deg = {0: "coincident", 1: "collinear", 2: "coplanar"}[eff_rank]
            return degeneracy == expected_deg and observability == "degenerate_rank"
        if reason == "thickness_below_numerical_floor":
            return (eff_rank == 3 and rel <= floor
                    and degeneracy in ("collinear", "coplanar")
                    and observability == "below_numerical_floor")
        if reason == "thickness_below_measurement_resolution":
            if (eff_rank != 3 or not (rel > floor) or resolution is None
                    or not (observed <= resolution)):
                return False
            if float(dims[0]) <= resolution:
                expected_deg = "coincident"
            elif float(dims[1]) <= resolution:
                expected_deg = "collinear"
            else:
                expected_deg = "coplanar"
            return (degeneracy == expected_deg
                    and observability == "below_measurement_resolution")
        return False
