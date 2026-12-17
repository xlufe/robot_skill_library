# Batch 1.3 整改实施报告

本批仅修复第三次独立验收明确提出的三个问题，未新增技能，未进入 Batch 2，未修改 PCA/SVD/协方差核心算法、`BaseSkill`、`SkillExecutor`、公共 MCP 接口、技能元数据或 `RobotAdapter`。

## 一、修复 RMS 厚度检查导致的正常退化点云误拒

### 整改前复现

给定三点：

```python
points = [[0, 0, 0], [1, 0, 1], [0, 1, 1]]
```

正常算法输出（见 [logs/before_false_reject_and_eigen_order.txt](logs/before_false_reject_and_eigen_order.txt)）：

- `dimensions_m[2] = 1.1102230246251565e-16`
- `rms_thickness_m = 1.1933953349202769e-16`
- `valid = False, failure_reason = "rank_deficient"`
- 旧验证器：`check=False, checks["geometry"]=False, all_checks_passed=False`，完整链错误返回 `verification_failed`。

同时按验收条件执行随机回归 `np.random.default_rng(16)`、厚度系数 `0.0, 1e-12, 1e-6, 1.0` 各 250 组：整改前第一组共面样本（系数 0.0）出现 **10 次误拒**，其余组 0 次。

根因：旧容差

```python
rms_bound_tol = 1e-9 * max(half_thickness, rms, 1e-300)
```

在 `half_thickness ≈ 5.55e-17`、`rms ≈ 1.19e-16` 时只剩 `1e-25` 量级；SVD/协方差/投影在整体尺度约 1 的点云上产生 `O(eps·scale)` 的浮点误差（本次超出量 `6.38e-17`），远大于以接近零的厚度自身计算的容差。

### 整改方案

保留 `RMS_thickness <= dimensions_m[2] / 2` 数学约束（Popoviciu 方差上界），不再用接近零的厚度作为绝对容差尺度，改为：

```
spatial_scale = max(max(dimensions_m), ||centroid_m||, sqrt(trace(covariance_m2)))
abs_tol = 128 * eps * spatial_scale
rel_tol = 1e-9 * max(half_thickness, rms_thickness_m)
accept if rms_thickness_m <= half_thickness + rel_tol + abs_tol
```

容差推导依据：

- 去均值、SVD、投影极值和方差统计均由 double 运算产生，舍入误差与点云整体尺度而非接近零的厚度成正比；`spatial_scale` 同时覆盖包围盒尺度、坐标偏移（`centroid_m`）与整体方差尺度（`sqrt(trace(Σ))`），因此大坐标偏移/不同整体尺度下容差同步按可表示精度缩放。
- 系数 `128·eps` 约为 `2.84e-14` 的相对尺度安全裕量。对 648 组覆盖尺度 `1e-3~1e3`、偏移 `0/1e3/1e6`、点数 `3~3000` 及厚度系数 `0/1e-12/1e-6/1` 的真实算法输出测量（[logs/worst_violation_ratio.txt](logs/worst_violation_ratio.txt)），最大的正向违反量为 `5.58·eps·spatial_scale`；`128·eps` 保留约 23 倍安全裕量。该容差不是固定米制大容差，随点云整体几何尺度与机器精度缩放。
- 继续保留相对容差 `1e-9` 与原有阈值边界测试；`RMS=100 m`（厚度 2 m）异常违反量 ~99 m，远大于任何尺度下的容差，仍被拦截。
- 仅校验输出字段，不重新执行 PCA/SVD；不跳过任何 `valid=False` 输出的一致性检查。

### 整改后结果

- 验收三点样本：`check=True, all_checks_passed=True`，经默认 MCP 服务返回 `status=success, valid=False, geometry_reliable=False, failure_reason="rank_deficient"`。
- 随机回归 1000 组：系数 0.0 / 1e-12 / 1e-6 / 1.0 误拒数分别为 **0 / 0 / 0 / 0**；总误拒 0/1000。
- `RMS=100 m` 异常输出继续被拒绝（含大偏移点云场景）。
- 原有边界测试（`half*(1+1e-10)` 接受、`half*(1+1e-8)` 拒绝等）原样保留并通过。

证据：[logs/before_false_reject_and_eigen_order.txt](logs/before_false_reject_and_eigen_order.txt)、[logs/after_false_reject_and_eigen_order.txt](logs/after_false_reject_and_eigen_order.txt)、[logs/tolerance_derivation.txt](logs/tolerance_derivation.txt)。

## 二、补齐特征值降序排列检查

### 整改前复现

正常长方体输出 `eigenvalues_m2 = [4.0, 2.25, 1.0]`，仅改为 `[1.0, 2.25, 4.0]`、其余字段不变时，整改前 `check=True, all_checks_passed=True`（见 [logs/before_false_reject_and_eigen_order.txt](logs/before_false_reject_and_eigen_order.txt)）。整改前检查了形状 `(3,)`、有限性、非负性与 `trace(Σ) ≈ Σλ`，但遗漏 `λ1 ≥ λ2 ≥ λ3` 顺序。

### 整改方案

保留现有形状、有限性、非负性及迹一致性检查，新增相邻特征值降序检查：

```
for (higher, lower) in ((λ1, λ2), (λ2, λ3)):
    tol_pair = 128 * eps * max(|higher|, |lower|)
    require lower <= higher + tol_pair
```

- 每对相邻特征值按自身量级使用双精度舍入容差，避免用全局最大特征值掩盖小数量级上的逆序（例如 `[1e6, 1e-6, 1e2]` 仍能识别后两对逆序）。
- 仅比较现有输出字段，不重新执行特征分解；超容差逆序通过 `check=False` 触发完整链 `verification_failed`。
- 覆盖完全逆序、相邻交换、相等、接近相等、零特征值、正常退化协方差与不同数量级协方差；既有 V1/V2/V3 检查继续保留。

### 整改后结果

- `[1, 2.25, 4]` 以及相邻交换 `[2.25, 4, 1]`、`[4, 1, 2.25]` 均 `check=False, geometry=False`，真实 MCP stdio 故障注入返回 `verification_failed`，ExecutionTrace 同步记录。
- 相等 `[2.25,2.25,2.25]`、接近相等降序、零特征值 `[2,1,0]`、不同数量级降序 `[1e6,1e2,1e-6]`、实际退化共面协方差均通过。
- 保留原有形状/有限/非负/迹一致性测试且全部通过。

## 三、测试、兼容性与交付

- 新增 `tests/unit/test_geometry_verify_batch1_3.py`（6 项）与 `tests/integration/test_geometry_verify_mcp_batch1_3.py`（2 项）及测试专用 fault server `tests/integration/verify_fault_server_batch1_3.py`。
- 真实 MCP stdio 验证通过：默认服务器执行三个共面点得到 `success + valid=false`；故障服务器逆序特征值返回 `verification_failed`；Batch 1.2 四个反例与 V1/V2/V3 三个反例共七个历史反例全部继续被拦截；ExecutionTrace 最终状态与结果一致。
- 隔离副本完整回归：单元 541（通过 537，跳过 4）、集成 428（通过 423，跳过 5）、LLM-MCP 215 通过，退出码均为 0；相对基线 535/426/215 分别增加 6/2 项新测试，无新增失败。
- 隔离 SciPy/MuJoCo 环境重新执行各批次新增测试 84 项全部通过，可选专项 10 项通过。详见 [test_report.md](test_report.md)。
- 保留 78 个技能（L1 28 / L2 46 / L3 4）、9 个 MCP 工具及公共接口；未修改历史 `Batch 1`、`Batch 1.1`、`Batch 1.2` 文件与日志。V1/V2/V3 证据已归档到本目录 `logs/`。
- 未自行宣布验收通过或冻结，未进入 Batch 2，未执行 Git commit/push/历史重置。