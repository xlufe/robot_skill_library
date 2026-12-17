# Batch 1.1 算法与行为对照

## 1. PCA 几何估计退化判断

### 修改前

```
X = P - mean(P)
C = XᵀX / N
λ, V = eigh(C)（降序）
rank = np.linalg.matrix_rank(X)        # 容差 ≈ max(N,3)·eps·s1
valid = (rank == 3)
failure_reason = "" if valid else "rank_deficient"
```

适用范围/边界：仅能区分“去中心矩阵数值秩是否 3”。`matrix_rank` 的相对容差无法识别高于浮点相对容差但仍远低于双精度 Gram/特征分解可分辨厚度的噪声（例如 1e-9 相对厚度的平面）；也不考虑唯一独立点数量的仿射秩上限和坐标平移导致的舍入绝对尺度。`[1.5, -2, 0.3]` 全重合点因去均值舍入返回 `rank=1`。

### 修改后

保留 PCA 协方差、`eigh` 主轴、右手基与 OBB 构造不变；退化判断改用去中心矩阵 `X` 的 SVD 奇异值 `s1 ≥ s2 ≥ s3`：

```
eps = float64 eps
tol_num = max(max(N,3)·eps·s1, max(N,3)·eps·√N·max|P|)
numerical_rank = #{s_i > tol_num}
N_unique = len(unique(P))
affine_rank_cap = min(3, N_unique - 1)
effective_rank = min(numerical_rank, affine_rank_cap)
relative_thickness = s3 / s1  (s1>0 否则 0)
relative_thickness_floor = √(max(N,3)·eps)
rms_thickness = s3 / √N
observed_thickness = dimensions_m[2]   # 沿最小方差 PCA 轴的全跨度
```

判定顺序：

1. `effective_rank = 0/1/2` → `coincident/collinear/coplanar`，`failure_reason="rank_deficient"`，`valid=false`。
2. `effective_rank = 3` 且 `relative_thickness <= relative_thickness_floor` → 按 `s2/s1` 是否同样低于底噪分为 `collinear`/`coplanar`，`failure_reason="thickness_below_numerical_floor"`，`valid=false`。
3. 若提供 `measurement_resolution_m` 且 `observed_thickness <= measurement_resolution_m` → 按可见跨度归为 `coincident/collinear/coplanar`，`failure_reason="thickness_below_measurement_resolution"`，`valid=false`。
4. 否则 `degeneracy_type="none"`，`valid=true`，`geometry_reliable=true`。

数学依据/适用范围：

- 数值秩容差同时覆盖相对奇异值误差与“坐标表示/算术均值去中心”的绝对舍入误差；用 `max|P|` 使大坐标偏移下的舍入尺度被计入，但不改变尺度不变性。
- `relative_thickness` 是 `s3/s1 = √(λmin/λmax)`，与平移、整体尺度无关；`√(max(N,3)ε)` 是二阶矩/协方差特征分析在双精度下可分辨的最小相对奇异值尺度。它只描述**浮点数值底噪**，不是传感器噪声假设。
- 未提供 `measurement_resolution_m` 时不使用固定米制阈值，也不假定噪声水平；真实薄板只要厚度高于数值底噪仍为 `valid=true`。提供分辨率时按调用方声明的物理分辨率判断最小可分辨厚度。
- `valid` 判定范围比旧版**收窄**：加入有效秩上限与两类几何退化；原输出字段全部保留（`rank` 保持数值矩阵秩含义），新增诊断字段列出全部新语义。当旧调用方依赖“噪声平面 valid=true”时行为发生变化，须检查 `valid`/`degeneracy_type`；正常盒体、旋转盒体、球、圆柱、薄板均保持 `valid=true`（薄板在未给过大分辨率时）。

### 修改前后实测对照

证据：[logs/before_after_pca_ransac.txt](logs/before_after_pca_ransac.txt)、[logs/numerical_validation_with_optional.json](logs/numerical_validation_with_optional.json)。

| 输入 | 修改前 | 修改后 |
|---|---|---|
| 3 个非共线点 | valid=false, rank=2 | valid=false, effective_rank=2, coplanar, rank_deficient |
| 精确共面 100 点 | valid=false, rank=2 | valid=false, effective_rank=2, coplanar, rank_deficient |
| 平面 + 1e-9 m 噪声 | valid=true, rank=3（误判） | valid=false, coplanar, thickness_below_numerical_floor（相对厚度 1.61e-9 < 底噪 2.98e-7） |
| 直线 + 1e-9 m 扰动 | valid=true, rank=3（误判） | valid=false, collinear, thickness_below_numerical_floor |
| 全重合 `[1.5,-2,0.3]` | valid=false, rank=1（舍入假象） | valid=false, rank=0, effective_rank=0, coincident |
| 1×1×1e-3 m 薄板，无分辨率 | valid=true | valid=true, none, relative_thickness=1.58e-3 > 底噪 2.32e-7 |
| 同一薄板，分辨率 1e-4 m | valid=true | valid=true, above_measurement_resolution |
| 同一薄板，分辨率 1e-2 m | valid=true | valid=false, thickness_below_measurement_resolution |
| 2×3×4 m 正常盒、旋转盒、球、圆柱、1e6 m 偏移小盒、1e-3/1e3 缩放 | valid=true | valid=true；球/圆柱连续歧义保持 true；大偏移尺寸误差 < 2e-10 m |

## 2. RANSAC 平面分割（重复点）

### 修改前

- 任意重复坐标直接 `valid=false, failure_reason="duplicate_points"`。
- 在全部输入行上采样和评分：若允许重复，重复次数会线性放大候选平面共识分数，重复离群点可压过真实平面；返回索引直接对应原始行但无唯一/重复统计。

### 修改后

```
U = unique(P)                 # 排序后的唯一坐标
if N<3: insufficient_points
if |U|<3: duplicate_points + failure_detail (all_points_coincident / insufficient_unique_points)
if rank(U-center) < 2: collinear_points
for iterations:
    sample a,b,c from U without replacement
    if cross magnitude degenerate: degenerate_sample_count += 1; continue
    n = normalized cross; d = |U·n - a·n|
    score candidate on U: (#inliers, -sum residual²)
refit n,d by SVD on U[best_inliers] (rank check on U)
residual = P·n + d             # 全部原始点
mask = |residual| <= eps
inlier_indices = flatnonzero(mask); outlier_indices = flatnonzero(~mask)
```

设计依据与权重说明：

- **采样/评分/重拟合**均在唯一坐标集等权进行：重复副本不增加共识票数，不改变最小二乘/ SVD 平面，避免重复点偏置。
- **残差掩码与 RMS**在全部原始输入点上计算：返回的索引必须与原始输入对齐；同坐标副本残差相同，因此副本归属一致。RMS 按原始内点等权统计以保持原字段“原始内点均方根残差”的兼容语义。
- 退化三点采样跳过而不是终止；全部唯一点共线仍通过预检查失败。
- `failure_reason` 保留旧字符串兼容（`duplicate_points` 仍表示独立点不足），新增 `failure_detail` 细分；新增诊断字段不改变旧字段语义。随机数机制保持 `default_rng(seed)`，唯一点字典序确保同输入/参数/种子可复现。

### 修改前后实测对照

| 场景 | 修改前 | 修改后 |
|---|---|---|
| 10000 点中 1 组重复 | valid=false, duplicate_points | valid=true, unique=9999, dup=1, inliers=10000 |
| 10% 重复率 | valid=false | valid=true, unique=90, dup=10, inliers=100 |
| 50% 重复率 | valid=false | valid=true, unique=50, dup=50, inliers=100 |
| 90% 重复率 | valid=false | valid=true, unique=20, dup=180, inliers=200 |
| 全部点重合 | valid=false, duplicate_points | valid=false, duplicate_points, failure_detail=all_points_coincident |
| 仅两个独立点 | valid=false, duplicate_points | valid=false, duplicate_points, failure_detail=insufficient_unique_points |
| 三个独立非共线点 | valid=true | valid=true（平面精确，索引完整） |
| 30 平面点 + 500 份同一离群点 | 直接拒绝 | valid=true，平面 z=0，500 副本全部外点 |
| 混合共线群与平面点 | 若无重复可拟合 | valid=true，主平面 80 内点/25 外点，退化采样被跳过 |
| 同种子重复执行 | — | 所有输出逐项一致；打乱输入几何解不变、索引重映射正确 |

## 3. SciPy 近邻后端（可选）

- 距离定义：欧氏距离；对每个查询点排除**自身索引**，包含同坐标其他点，取 k 个最近邻平均距离。
- 修改前 `cKDTree.query(k+1)` 丢弃第 1 列，隐含假设第 1 列是自身；在重复点和等距邻居时依赖并列排序，虽然距离多重集通常相同，但语义不明确。
- 修改后 `cKDTree.query(k+1)` 按每行全局索引显式将自身项置 `inf`，排序取前 k 项求均值，与 NumPy 后端完全同一规则。
- 两后端继续共享 `means.mean() + std_ratio * means.std()` 阈值和 `means <= threshold` 保留规则；SciPy 仅在显式选择时导入，缺失抛 `ValidationError`。
- 实测 100/1000/10000 点及重复/等距/全重合/阈值边界：最大平均距离差 ≤ 4.44e-16 m，阈值差 ≤ 1.11e-16，索引/掩码/输出点云完全一致；隔离环境 10000 点 NumPy 1.80 s / SciPy 0.018 s，峰值内存 14.8 MB / 2.6 MB（机器相关，只作本次记录）。

## 4. 机器人模型解析（仅验证，无算法改动）

- URDF 固定轴 RPY：`Rz(yaw) Ry(pitch) Rx(roll)`；关节轴归一化；revolute 用 Rodrigues，prismatic 沿轴平移；连续固定段按父到子连乘，链尾固定段写入 `end_effector_offset`；缺失速度保留 `None`。
- MJCF 默认角度为 degree（文档约定），hinge range 随角度转弧度，slide 为米；body 旋转支持 quat（wxyz→xyzw）、euler（eulerseq 大小写约定）、axisangle；关节锚点变换 `T · Trans(a) · Motion(q) · Trans(-a)`；非单位基座变换通过选择 `base_link="base"` 或 `"world"` 体现。
- 独立矩阵对照与 MuJoCo 4.1.0 对照误差均在 1e-15 量级（位置/旋转）及 1e-10（Jacobian 有限差分），详见 [numerical_validation.md](numerical_validation.md)。

## 5. MCP 与验证机制

- `_GeometrySkill.verify` 返回 `VerificationInfo(True, checks)`；`BaseSkill.run` 使用 `all_checks_passed() = passed and all(checks.values())`，任一检查为 false 时状态为 `verification_failed`，而不是仅看构造首参。本批未改该机制，而是补齐各技能检查项并用真实 stdio 破坏输出证明拦截生效。
- 强化检查：`ProjectPointsSkill` 增加 `pixels` 二维形状、`depth_m` 一维/长度/索引对齐、有限值；`SegmentPlaneSkill` 增加失败 detail 与唯一/重复计数与总数一致检查；`EstimateObjectGeometryFromPointsSkill` 增加新旧秩关系、独立点数仿射上限、相对厚度范围、退化类型枚举、分辨率参数、`geometry_reliable==valid` 等一致性检查。
- 边界：`verify` 仅接收输出结果（无原始输入），因此检查的是技能声明的结构/不变量与数值一致性，不重新执行全部算法比对任意输入→输出语义；破坏测试覆盖每个技能至少一个违反声明检查的错误输出。