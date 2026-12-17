# Batch 1.3 数值验证与容差推导

原始证据均位于本批 `logs/`：
[before_false_reject_and_eigen_order.txt](logs/before_false_reject_and_eigen_order.txt)、
[after_false_reject_and_eigen_order.txt](logs/after_false_reject_and_eigen_order.txt)、
[tolerance_derivation.txt](logs/tolerance_derivation.txt)、
[worst_violation_ratio.txt](logs/worst_violation_ratio.txt)。

## 1. RMS 上界约束与容差推导

### 数学约束

对点云在最小 PCA 轴上的投影坐标 `z_i`，算法输出：

- 投影跨度（观测厚度）`d = dimensions_m[2] = max(z) - min(z)`
- 均方根厚度 `rms_thickness_m = s3 / sqrt(N) = sqrt(λ_min) = std(z)`

由 Popoviciu 方差上界，对任意位于区间长度 `d` 内的分布有 `Var(z) <= d²/4`，即：

```
rms_thickness_m <= dimensions_m[2] / 2
```

该关系在有效与正常退化输出中均成立。数值计算中 `z_i` 来自去均值坐标经 SVD 旋转矩阵投影，存在浮点舍入误差，必须允许基于整体点云尺度与机器精度的容差，而不能以接近零的厚度 `d` 自身作为容差尺度。

### 整改后容差

```
S            = max(max(dimensions_m), ||centroid_m||, sqrt(trace(covariance_m2)))
eps          = 2.220446049250313e-16
abs_tol      = 128 * eps * S
rel_tol      = 1e-9 * max(d/2, rms_thickness_m)
rms_ok       = rms_thickness_m <= d/2 + rel_tol + abs_tol
```

依据：

- 去均值、SVD、矩阵旋转投影和方差统计的浮点误差量级为 `O(eps · 坐标/点云尺度)`；`S` 同时覆盖包围盒尺度、质心坐标偏移和整体方差尺度。坐标偏移大时表示精度下降，容差按 `eps·S` 同步缩放；接近零厚度时仍由点云整体尺度提供绝对容差。
- 对有代表性的真实算法输出做了 648 组扫描（厚度系数 `0/1e-12/1e-6/1` × 整体尺度 `1e-3/1/1e3` × 偏移 `0/[1e3,-2e3,5e2]/[1e6,-2e6,5e5]` × N `3/10/30/300/1000/3000`），观测到的最大正向超出量为 `5.58 · eps · S`；选择系数 `128` 保留约 23 倍安全裕量。该扫描 648 组在整改后验证器下 0 误拒（`logs/worst_violation_ratio.txt`）。
- 相对容差 `1e-9` 沿用 Batch 1.2 已通过验收的边界语义；绝对容差相对几何尺度为 `128·eps ≈ 2.84e-14`，属于双精度可分辨舍入范围，不是固定米制大容差。`RMS=100 m`（厚度 2 m）的异常超出量约 99 m，仍会被拦截；大坐标偏移场景下同样拦截。

### 验收三点样本实际数值

证据：[logs/tolerance_derivation.txt](logs/tolerance_derivation.txt)。

| 量 | 数值 |
|---|---:|
| `dimensions_m` | `[1.414213562373095, 1.2247448713915892, 1.1102230246251565e-16]` |
| `centroid_m` | `[1/3, 1/3, 2/3]`，范数 `0.816496580927726` |
| `sqrt(trace(covariance_m2))` | `0.816496580927726` |
| `spatial_scale S` | `1.414213562373095` |
| `half_thickness = d/2` | `5.551115123125783e-17` |
| `rms_thickness_m` | `1.1933953349202769e-16` |
| 超出量 `rms - d/2` | `6.382838226076986e-17` |
| `abs_tol = 128·eps·S` | `4.019436694230464e-14` |
| `rel_tol` | `1.1933953349202768e-25` |
| 总容差 | `4.0194366942423977e-14` |
| 超出量 / 总容差 | `0.001588`（在容差内，通过） |

整改前后：

| 检查项 | 整改前 | 整改后 |
|---|---|---|
| 三点共面正常输出 `check` | False（误拒） | True |
| `verification.checks["geometry"]` | False | True |
| `all_checks_passed` | False | True |
| 经默认 MCP 服务执行状态 | verification_failed | success，valid=False，geometry_reliable=False，rank_deficient |
| 1000 组随机回归误拒数 | 10（全部在 z=0 第一组 250 个） | 0（0/250, 0/250, 0/250, 0/250） |

1000 组随机回归严格按独立验收条件生成（`np.random.default_rng(16)`；每个厚度系数 250 组，`x = rng.normal(size=(30,3)); x[:,2] *= z; x = x @ qr(...)[0]`；z=`0.0,1e-12,1e-6,1.0`）。整改后统计：总 1000 组，valid=True 共 500 组，valid=False 共 500 组，全部通过验证器（0 误拒）。此外单元测试覆盖 3 种整体尺度 × 3 种坐标偏移 × 随机旋转的正常三维云及共面/共线/重合退化云、验收三点样本、RMS=100 m 异常与大偏移异常，全部符合预期。

## 2. 特征值降序检查

### 规则与容差

保留 `eigenvalues_m2` 形状 `(3,)`、有限、非负及 `trace(covariance_m2) ≈ sum(eigenvalues_m2)`（`rel_tol=1e-9`）检查，新增：

```
for (higher, lower) in ((λ1, λ2), (λ2, λ3)):
    pair_tol = 128 * eps * max(|higher|, |lower|)
    require lower <= higher + pair_tol
```

按每对相邻特征值自身量级选择舍入容差，避免全局尺度掩盖小数量级上的逆序（如不同数量级协方差的后两对）；正常 `eigh` 返回的升序特征值反转后本身严格非增，容差仅吸收合理的双精度舍入，不重新执行特征分解。

### 覆盖结果

| 类别 | 输入特征值（协方差迹同步构造） | 预期 | 实际 |
|---|---|---|---|
| 正常长方体 | `[4.0, 2.25, 1.0]` | 接受 | 通过 |
| 完全逆序 | `[1.0, 2.25, 4.0]` | 拒绝 | `check=False`，完整链/真实 MCP 为 `verification_failed` |
| 相邻交换 0-1 | `[2.25, 4.0, 1.0]` | 拒绝 | 拒绝 |
| 相邻交换 1-2 | `[4.0, 1.0, 2.25]` | 拒绝 | 拒绝 |
| 相等特征值 | `[2.25, 2.25, 2.25]` | 接受 | 通过 |
| 接近相等（降序） | `[2.000000000001, 2.0, 1.0]` | 接受 | 通过 |
| 接近相等（明显逆序） | `[2.0, 2.000000000001, 1.0]` | 拒绝（差 1e-12 > pair_tol≈5.7e-14） | 拒绝 |
| 容差内舍入（降序） | `[2.0+1e-15, 2.0, 1.0]` | 接受 | 通过 |
| 零特征值 | `[2.0, 1.0, 0.0]`；逆序 `[1.0, 0.0, 2.0]` | 接受 / 拒绝 | 通过 / 拒绝 |
| 正常退化协方差（实际共面输出） | 实际 `eigenvalues_m2` 与逆序副本 | 接受 / 拒绝 | 通过 / 拒绝 |
| 不同数量级（降序） | `[1e6, 1e2, 1e-6]`、`[1e6, 1e-6, 0.0]` | 接受 | 通过 |
| 不同数量级（逆序/交换） | `[1e6, 1e-6, 1e2]`、`[1e-6, 1e2, 1e6]` | 拒绝 | 拒绝 |
| 形状/有限/非负/迹一致性 | 既有 Batch 1.2 测试保留并执行 | 违规拒绝 | 全部通过 |

## 3. V1/V2/V3 历史反例归档结果

归档日志：[logs/archive_batch1_2_before_counterexamples_v1_v3.txt](logs/archive_batch1_2_before_counterexamples_v1_v3.txt)、[logs/archive_batch1_2_after_counterexamples_v1_v3.txt](logs/archive_batch1_2_after_counterexamples_v1_v3.txt)。

- 整改前：V1 `dimensions_m[2]=0` 无分辨率、V2 分辨率 0.01 且 `rms=100 m`、V3 特征值全零均 `check=True/all_checks_passed=True`。
- 整改后（本批回归再次确认）：三者均 `check=False, geometry=False`；真实 MCP stdio 故障注入返回 `verification_failed`，ExecutionTrace 同步记录。本批 RMS 容差调整后 V1/V2/V3 与历史 Batch 1.2 四个反例（共七个）全部继续拦截。

## 4. MCP stdio 与 ExecutionTrace

`logs/new_batch1_3_tests_plain.txt` 记录：

- 默认 MCP server 三个共面点：`status=success`，`valid=false`，`geometry_reliable=false`，`failure_reason=rank_deficient`，`verification.passed=true` 且所有 checks 为 true，trace step 状态/输出/验证与最终结果一致。
- Batch 1.3 fault server：逆序特征值 + 历史七个反例共 8 个错误注入均返回 `status=verification_failed`，`verification.passed=true` 但 `checks["geometry"]=false`，非空 error 消息，trace step 状态与最终结果一致、输出与验证信息一致；普通非故障 `frame_id` 仍为 `success`。
- 隔离可选环境中各批次新增测试 84/84 通过，可选 SciPy/MuJoCo 专项 10/10 通过。