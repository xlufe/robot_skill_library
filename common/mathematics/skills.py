"""common.mathematics.skills — 向量归一化、SE(3) 点变换与线段插值技能（L1）。

三个技能都是纯计算（不依赖机器人适配器或世界状态），数值契约统一由
``common._validation`` 校验，失败时抛 ``core.exceptions.ValidationError``：

- ``NormalizeVectorSkill``：D 维非零有限向量的欧几里得归一化；
- ``TransformPointsSkill``：严格 SE(3) 刚体变换作用于 (N,3) 点集；
- ``InterpolateSegmentSkill``：D 维线段端点的均匀参数直线插值。

参考约定：ROS 2 geometry2/tf2、Eigen、SciPy——右手坐标系，长度单位 m，
变换语义为 source→target（``p_target = R p_source + t``），与 tf2
``TransformStamped``（header.frame_id=target、child_frame_id=source）一致。
"""
from __future__ import annotations

import numpy as np

from common._validation import as_point_cloud, as_vector, require_homogeneous_transform
from core import (
    BaseSkill, SkillCategory, SkillLevel, SkillMetadata, SkillParameter,
    ValidationError, VerificationInfo,
)


class NormalizeVectorSkill(BaseSkill):
    """把有限实向量归一化为欧几里得单位向量（支持单条与批量）。

    数学（D 维欧氏空间，逐向量计算）::

        ‖v‖₂ = sqrt( Σ_{i=1..D} vᵢ² )
        v̂    = v / ‖v‖₂        （要求 ‖v‖₂ > eps）

    输入形状：``(D,)`` 单条或 ``(N, D)`` 批量（N>=1、D>=1）；输出 ``unit_vector``
    与输入同形，``norm`` 在单条时为标量、批量时为 ``(N,)``。批量中任意一行
    ``‖vᵢ‖₂ <= eps`` 时整批拒绝（不做逐行静默跳过），避免把浮点噪声放大成
    任意方向的“单位向量”。``eps`` 是数值零向量判据，不是补齐容差。
    """

    DEFAULT_EPS = 1e-12
    UNIT_NORM_ATOL = 1e-9

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.math.normalize_vector", name="Normalize Vector",
            description="把有限实向量归一化为单位向量；支持 (D,) 单条与 (N,D) 批量输入并返回范数",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"vector": "np.ndarray"},
            outputs={"unit_vector": "np.ndarray", "norm": "np.ndarray"},
            parameter_specs=(
                SkillParameter(
                    "eps", "float", required=False, default=cls.DEFAULT_EPS,
                    description="判定零向量的范数阈值",
                    unit="dimensionless", value_range=(0.0, 1.0),
                    semantic="数值零向量判据：‖v‖₂ <= eps 时拒绝归一化（严格大于才计算）",
                ),
            ),
            units={"unit_vector": "dimensionless", "norm": "dimensionless"},
            output_semantics={
                "unit_vector": "与输入同向的单位向量；输入 (D,) 时输出 (D,)，输入 (N,D) 时输出 (N,D)",
                "norm": "输入向量的欧几里得 2-范数；输入 (D,) 时为标量 float，输入 (N,D) 时为 (N,) 数组",
            },
            scope="任意非零有限实向量：单条 (D,) 或批量 (N,D)，逐行归一化；批量中任一行为零/近零向量时整批拒绝",
            frame_requirement=(
                "无坐标系语义：vector 与 unit_vector 是同一参考系下的分量向量，"
                "本技能不做坐标变换"
            ),
            unsupported_conditions=(
                "零向量或 ‖v‖₂ <= eps（批量中任意一行即整批拒绝）",
                "含 NaN/Inf",
                "0 维或 3 维及以上数组",
                "空数组（size=0）",
            ),
            success_criteria=(
                "输出 unit_vector 与输入同形且 ‖unit_vector‖₂ 与 1 的偏差 <= 1e-9（批量逐行）",
                "单位向量与输入方向一致（内积 > 0）",
            ),
            tags=["math", "vector", "batch"],
            math_formula="v̂ = v / ‖v‖₂, ‖v‖₂ = sqrt(Σ vᵢ²)（单条与批量逐行同式）",
            algorithm="对 (D,) 直接取 2-范数；对 (N,D) 沿最后一维求范数并广播相除；"
                      "先统一检查有限性并定位无效行，任一行范数 <= eps 时抛 VALIDATION_ERROR 并返回 invalid_rows",
            exceptions=(
                "VALIDATION_ERROR: vector 非有限/0 维/3 维/空数组",
                "VALIDATION_ERROR: 批量中存在零范数行（invalid_rows 列出索引）",
            ),
            examples=(
                {"inputs": {"vector": [3.0, 4.0, 0.0]},
                 "outputs": {"unit_vector": [0.6, 0.8, 0.0], "norm": 5.0}},
                {"inputs": {"vector": [[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]]},
                 "outputs": {"unit_vector": [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
                             "norm": [5.0, 2.0]}},
            ),
        )

    @staticmethod
    def _as_batch_vector(value, name="vector") -> np.ndarray:
        """把输入转换为 (D,) 或 (N,D) 的有限非空 float 数组。"""
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name} 必须为数值数组", name=name,
                                  actual=type(value).__name__) from exc
        if array.ndim not in (1, 2):
            raise ValidationError(f"{name} 必须为 (D,) 或 (N,D) 数组", name=name,
                                  ndim=array.ndim, shape=array.shape)
        if array.size == 0 or (array.ndim == 2 and (array.shape[0] == 0 or array.shape[1] == 0)):
            raise ValidationError(f"{name} 不能为空数组", name=name, shape=array.shape)
        if not np.all(np.isfinite(array)):
            raise ValidationError(f"{name} 必须全部为有限值（拒绝 NaN/Inf）", name=name)
        return array

    def execute(self, inputs, context):
        """计算 v̂ = v / ‖v‖₂：单条返回标量范数，批量沿最后一维逐行归一化。"""
        vector = self._as_batch_vector(inputs["vector"], "vector")
        eps = float(inputs.get("eps", self.DEFAULT_EPS))
        if vector.ndim == 1:
            norm = float(np.linalg.norm(vector))
            if norm <= eps:
                raise ValidationError(
                    "向量范数不超过零向量阈值，无法归一化",
                    skill_id=self.metadata.skill_id, norm=norm, eps=eps)
            return {"unit_vector": vector / norm, "norm": norm}
        norms = np.linalg.norm(vector, axis=1)
        invalid_rows = np.flatnonzero(norms <= eps).tolist()
        if invalid_rows:
            raise ValidationError(
                "批量输入中存在零/近零向量行，整批拒绝",
                skill_id=self.metadata.skill_id,
                invalid_rows=invalid_rows, eps=eps,
                invalid_norms={int(i): float(norms[i]) for i in invalid_rows[:16]},
            )
        return {"unit_vector": vector / norms[:, None], "norm": norms}

    def verify(self, result, context=None):
        """后置条件：unit_vector 与输入同形、全有限、逐行范数 ≈ 1。"""
        unit = np.asarray(result["unit_vector"], dtype=float)
        finite = bool(unit.size) and bool(np.all(np.isfinite(unit)))
        if unit.ndim == 1:
            norms = np.array([float(np.linalg.norm(unit))])
        elif unit.ndim == 2:
            norms = np.linalg.norm(unit, axis=1)
        else:
            norms = np.array([np.nan])
        unit_norm_ok = bool(finite and np.all(np.abs(norms - 1.0) <= self.UNIT_NORM_ATOL))
        shape_ok = unit.ndim in (1, 2)
        return VerificationInfo(
            finite and unit_norm_ok and shape_ok,
            {"finite": finite, "shape_single_or_batch": shape_ok, "unit_norm": unit_norm_ok},
        )


def transform_points(transform, points):
    """Validated rigid transform shared by math and camera computations."""
    transform = require_homogeneous_transform(transform, "transform")
    raw = np.asarray(points, dtype=float)
    if raw.ndim == 1:
        point = as_vector(points, "points", length=3)
        return transform[:3, :3] @ point + transform[:3, 3]
    points = as_point_cloud(points, "points")
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    return (homogeneous @ transform.T)[:, :3]


class TransformPointsSkill(BaseSkill):
    """用 SE(3) 刚体变换矩阵把点（单点或点集）从 source 系变换到 target 系。

    数学（齐次坐标，单点与批量形式等价）::

        p_target = R · p_source + t                    （单点，p ∈ R³）
        [p_target; 1] = T · [p_source; 1]              （T = [[R, t], [0, 1]] ∈ SE(3)）
        P_target = P_source · Rᵀ + t                   （批量，P ∈ R^{N×3}）

    输入形状：``(3,)`` 单点或 ``(N,3)`` 点集（N>=1）；输出与输入同秩：
    ``(3,)`` 或 ``(N,3)``。批量实现补齐次坐标列一次齐次乘法：
    ``(homogeneous @ T.T)[:, :3]``。只接受严格 SE(3)：最后一行 ``[0,0,0,1]``、
    旋转块正交且 det=+1；投影/缩放/剪切矩阵会被拒绝，而不是静默丢弃 w 分量后错算。
    """

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.math.transform_points", name="Transform Points",
            description="用 4x4 齐次变换矩阵把 (3,) 单点或 (N,3) 点集从 source 系变换到 target 系",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"transform": "np.ndarray", "points": "np.ndarray"},
            outputs={"transformed": "np.ndarray"},
            units={
                "transform": "m (translation); rotation dimensionless",
                "points": "m",
                "transformed": "m",
            },
            frame_requirement=(
                "transform 必须是 T_target_source（source→target，等价 ROS 2 TransformStamped："
                "header.frame_id=target、child_frame_id=source）；points 在 source 系，"
                "输出在 target 系"
            ),
            output_semantics={
                "transformed": "点/点集在 target 系中的坐标：输入 (3,) 时输出 (3,)，"
                               "输入 (N,3) 时输出 (N,3)，单位 m",
            },
            scope=(
                "仅支持 SO(3)+平移的刚体变换（SE(3)）；拒绝非齐次/投影/缩放矩阵；"
                "支持 (3,) 单点与 (N,3) 点集，N>=1"
            ),
            unsupported_conditions=(
                "transform 非 4x4",
                "最后一行非 [0,0,0,1]",
                "旋转块非正交或 det != +1",
                "points 既非 (3,) 也非 (N,3)",
                "空点集 N=0",
                "含 NaN/Inf",
            ),
            success_criteria=(
                "输出形状与输入 points 同秩（单点 (3,)，点集 (N,3)）",
                "刚体变换保持点间欧氏距离",
            ),
            tags=["math", "geometry", "batch"],
            math_formula="p_target = R·p_source + t；批量 P_target = P_source·Rᵀ + t",
            algorithm="校验 SE(3) 后：单点用 R·p+t；批量补 1 列齐次坐标做一次矩阵乘法 (P_h @ T.T)[:, :3]",
            exceptions=(
                "VALIDATION_ERROR: transform 非 SE(3)",
                "VALIDATION_ERROR: points 形状非法/空/含非有限值",
            ),
            examples=(
                {"inputs": {"transform": [[1, 0, 0, 0.1], [0, 1, 0, 0.2],
                                          [0, 0, 1, 0.3], [0, 0, 0, 1]],
                            "points": [1.0, 2.0, 3.0]},
                 "outputs": {"transformed": [1.1, 2.2, 3.3]}},
                {"inputs": {"transform": [[1, 0, 0, 0.1], [0, 1, 0, 0.2],
                                          [0, 0, 1, 0.3], [0, 0, 0, 1]],
                            "points": [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]},
                 "outputs": {"transformed": [[1.1, 2.2, 3.3], [0.1, 0.2, 0.3]]}},
            ),
        )

    def execute(self, inputs, context):
        """执行刚体点变换：单点返回 (3,)，点集返回 (N,3)。"""
        return {"transformed": transform_points(inputs["transform"], inputs["points"])}

    def verify(self, result, context=None):
        """后置条件：输出为 (3,) 或 (N,3)（N>=1）且全有限。"""
        transformed = np.asarray(result["transformed"], dtype=float)
        single_ok = transformed.shape == (3,)
        batch_ok = transformed.ndim == 2 and transformed.shape[1] == 3 and len(transformed) >= 1
        finite = bool(transformed.size) and bool(np.all(np.isfinite(transformed)))
        return VerificationInfo(
            (single_ok or batch_ok) and finite,
            {"single_or_batch_shape": single_ok or batch_ok, "finite": finite},
        )


class InterpolateSegmentSkill(BaseSkill):
    """在 D 维直线段上做均匀参数插值，生成含首尾端点的离散点序列。

    数学（t_i 为归一化参数，包含两端）::

        p(t) = (1 − t) · start + t · end ,   t ∈ [0, 1]
        t_i  = i / (steps − 1)           ,   i = 0..steps−1
        P    = start + t · (end − start) ,   t 为列向量 (steps,1)

    均匀参数化下相邻点差分恒为 ``(end − start) / (steps − 1)``；t=0、t=1 分别
    精确对应 start 与 end。``steps`` 上限 1e6 用于防止一次性分配耗尽内存。
    """

    MIN_STEPS = 2
    MAX_STEPS = 1000000
    UNIFORM_STEP_ATOL = 1e-12

    @classmethod
    def build_metadata(cls):
        return SkillMetadata(
            skill_id="common.math.interpolate_segment", name="Interpolate Segment",
            description="对 D 维线段端点做均匀参数直线插值，输出含首尾端点的点序列",
            category=SkillCategory.COMMON, level=SkillLevel.L1,
            inputs={"start": "np.ndarray", "end": "np.ndarray", "steps": "int"},
            outputs={"points": "np.ndarray"},
            parameter_specs=(
                SkillParameter(
                    "steps", "int", required=True,
                    description="插值采样点数，包含首尾端点",
                    unit="count", value_range=(2.0, 1000000.0),
                    semantic="输出点数；t_i = i/(steps−1)，i=0..steps−1",
                ),
            ),
            units={"points": "same as start/end"},
            output_semantics={
                "points": "从 start 到 end 的均匀参数直线插值，形状 (steps,D)，含首尾端点",
            },
            scope="一维向量端点（D>=1）的直线插值；均匀参数化、包含两端；steps 上限 1e6",
            frame_requirement=(
                "无坐标系语义：start/end/points 必须处于同一参考系，"
                "本技能不做坐标变换"
            ),
            unsupported_conditions=(
                "start/end 非一维",
                "start 与 end 形状不一致",
                "steps < 2 或 > 1e6",
                "含 NaN/Inf",
            ),
            success_criteria=(
                "points[0] == start",
                "points[-1] == end",
                "形状 (steps,D)",
                "相邻点差分恒定",
            ),
            tags=["math", "interpolation"],
            math_formula="p(tᵢ) = (1−tᵢ)·start + tᵢ·end, tᵢ = i/(steps−1), i=0..steps−1",
            algorithm="ts = linspace(0,1,steps)[:,None]；P = start + ts·(end−start)；"
                      "输出恒含首尾端点且相邻差分恒定",
            exceptions=(
                "VALIDATION_ERROR: steps 不在 [2, 1e6]（error_code=OUT_OF_RANGE）",
                "VALIDATION_ERROR: start/end 非一维、形状不一致或含非有限值",
            ),
            examples=(
                {"inputs": {"start": [0.0, 0.0], "end": [2.0, 4.0], "steps": 3},
                 "outputs": {"points": [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]]}},
            ),
        )

    def execute(self, inputs, context):
        """生成从 start 到 end 的均匀参数直线插值点。

        公式::

            p(t_i) = (1 − t_i)·start + t_i·end ,  t_i = i/(steps−1)
            实现：ts = linspace(0, 1, steps)；P = start + ts[:, None]·(end − start)

        只返回公开契约中的 ``points``，形状 (steps,D)。首尾端点等于
        start/end 的断言放在单元测试中完成（execute 无法在 verify 里访问输入）。
        """
        start = as_vector(inputs["start"], "start")
        end = as_vector(inputs["end"], "end")
        raw_steps = inputs["steps"]
        if isinstance(raw_steps, bool) or not isinstance(raw_steps, (int, np.integer)):
            raise ValidationError("steps 必须为整数", steps=raw_steps)
        steps = int(raw_steps)
        if steps < self.MIN_STEPS or steps > self.MAX_STEPS:
            raise ValidationError(
                f"插值采样点数必须在 [{self.MIN_STEPS}, {self.MAX_STEPS}] 内",
                skill_id=self.metadata.skill_id, steps=steps,
            )
        if start.shape != end.shape:
            raise ValidationError(
                "start 与 end 必须为形状相同的一维向量",
                start_shape=start.shape, end_shape=end.shape,
            )
        ts = np.linspace(0.0, 1.0, steps)[:, None]
        return {"points": start + ts * (end - start)}

    def verify(self, result, context=None):
        """后置条件：shape=(steps,D)、全有限、相邻差分恒定（均匀参数化）。

        逐行差分近似相等等价于 ``t_i = i/(steps−1)`` 的均匀参数化；首尾端点
        与输入 start/end 的一致性需要输入，因此由单元测试覆盖。
        """
        points = np.asarray(result["points"], dtype=float)
        shape_ok = points.ndim == 2 and points.shape[0] >= self.MIN_STEPS
        finite = bool(points.size) and bool(np.all(np.isfinite(points)))
        deltas = np.diff(points, axis=0) if shape_ok else np.empty((0, 0))
        uniform_step = bool(deltas.size) and bool(
            np.allclose(deltas, deltas[0], rtol=1e-9, atol=self.UNIFORM_STEP_ATOL)
        )
        return VerificationInfo(
            shape_ok and finite and uniform_step,
            {"shape_steps_by_d": shape_ok, "finite": finite, "uniform_step": uniform_step},
        )
