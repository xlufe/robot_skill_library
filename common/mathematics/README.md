# common/mathematics — 数学计算

状态：**已实现**。3 个已注册 L1 技能：向量归一化（支持单条/批量）、SE(3) 点变换
（支持单点/点集）、线段线性插值。数值契约统一由 [`common/_validation.py`](../_validation.py) 校验。

## 统一约定

- 向量/点集是 `numpy.ndarray`，float，拒绝 NaN/Inf；空输入一律拒绝。
- 长度单位 m、角度 rad（与 `core.types.COORDINATE_CONVENTIONS` 一致）。
- 批量输入不做隐式广播：形状契约显式声明，非法形状直接拒绝。

## `common.math.normalize_vector`

```
‖v‖₂ = sqrt(Σᵢ vᵢ²)
v̂    = v / ‖v‖₂        （要求 ‖v‖₂ > eps，默认 eps = 1e-12）
```

- 输入 `vector (D,)` 单条或 `(N,D)` 批量；输出 `unit_vector` 与输入同形，
  `norm` 单条为标量、批量为 `(N,)`。
- 批量中任意一行零/近零向量时**整批拒绝**，`invalid_rows` 给出索引。
- 0 维/3 维数组、空数组、NaN/Inf 均抛 `ValidationError`。
- `eps` 是数值零判据，不是容差：不会为极小向量补方向。

## `common.math.transform_points`

```
p_target = R · p_source + t                         （单点，(3,)）
P_target = P_source · Rᵀ + t                        （批量，(N,3)）
transformed = (P_h @ T.T)[:, :3]，P_h = [P_source, 1] ∈ R^{N×4}
```

- 输入 `transform (4,4) ∈ SE(3)`、`points` 为 `(3,)` 或 `(N,3)`；输出保持输入秩。
- `T` 必须满足：4×4、全有限、最后一行 `[0,0,0,1]`、左上 3×3 属于 SO(3)。
  非齐次/投影/缩放矩阵会被拒绝，不会静默丢弃 w 分量后错算。
- 变换方向 `T_target_source`（source→target），与 ROS 2 `TransformStamped`
  （`header.frame_id`=target、`child_frame_id`=source）一致。

## `common.math.interpolate_segment`

```
p(t_i) = (1 − t_i)·start + t_i·end
t_i    = i / (steps − 1),   i = 0..steps−1
```

- 输入 `start (D,)`、`end (D,)` 形状相同、`steps∈[2, 1e6]`；输出 `(steps,D)`。
- 均匀参数化，包含首尾端点；相邻点差分恒为 `(end − start)/(steps − 1)`。
- 2-D 输入、维度不一致、`steps` 越界（`error_code=OUT_OF_RANGE`）、NaN/Inf 均拒绝。

## 测试

- `tests/unit/test_common_math.py` — 基础回归（正常路径）
- `tests/unit/test_common_vectors.py` — 契约/边界/异常（NaN、空输入、非 SE(3)、维度）
- `tests/unit/test_common_batch.py` — 单条/批量 Shape、批量等价于逐行、非法元素与 invalid_rows

