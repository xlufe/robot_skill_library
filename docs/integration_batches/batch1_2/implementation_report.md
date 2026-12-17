# Batch 1.2 整改实施报告

本批仅修复 Batch 1.1 独立验收发现的两处 `verify` 内部一致性检查漏洞，不进入 Batch 2，不修改 PCA/RANSAC 核心算法、解析器、公共执行机制或运行时依赖。

## 一、整改前反例复现

在工作区修改前直接执行两个技能的 `check` / `verify`，四个独立验收反例全部错误通过（证据：[logs/before_counterexamples.txt](logs/before_counterexamples.txt)）：

| 反例 | 修改前 check | 修改前 all_checks_passed |
|---|---:|---:|
| `SegmentPlaneSkill`：`valid=True` 但 `failure_reason="no_consensus"` | True | True |
| `SegmentPlaneSkill`：输入两个点失败输出 `unique_point_count=99` | True | True |
| `EstimateObjectGeometryFromPointsSkill`：`valid=True` 但 `relative_thickness=0` | True | True |
| `EstimateObjectGeometryFromPointsSkill`：`valid=True` 但 `measurement_resolution_m` 大于 `dimensions_m[2]` | True | True |

根因：

- `SegmentPlaneSkill.check` 在 `valid=True` 分支未检查 `failure_reason` 为空；在失败分支只检查计数 `>=0`，未检查失败原因/细节枚举匹配、`rms_m is None`、`unique+duplicate == 原始索引总数`、分区完整性和失败类型对应的数量约束；计数也未校验整数类型。
- `EstimateObjectGeometryFromPointsSkill.check` 未把 `valid` 与 `effective_rank`、`relative_thickness`/`relative_thickness_floor`、`measurement_resolution_m`/`dimensions_m`、退化类型、失败原因、`thickness_observability`、`min_observable_thickness_m`、`geometry_reliable` 联合检查；`valid=True` 时若字段互相矛盾仍会通过。

## 二、整改内容

仅修改 [skills/perception/geometry.py](../../../skills/perception/geometry.py)：新增 `math` 导入与若干私有类型/数值/索引类型辅助函数，重写 `SegmentPlaneSkill.check` 与 `EstimateObjectGeometryFromPointsSkill.check` 的内部一致性判断（保留 `check(r)` 外部签名，内部 `_check` 捕获缺失字段/类型错误并在异常情况下返回 False，保证错误输出进入 `verification_failed` 而不是抛出执行异常）。未修改任何 `build_metadata`、输入/输出字段、技能 ID、核心算法或 `BaseSkill`。

### 1. SegmentPlaneSkill.check 修复

`valid=True` 时检查：

- `valid` 为布尔值；`failure_reason == ""` 且 `failure_detail == ""`。
- `unique_point_count`、`duplicate_point_count`、`degenerate_sample_count` 均为非负整数（拒绝 bool/float/字符串）。
- 内外索引均为 1D 整数 `np.ndarray`；两者拼接排序后必须精确等于 `0..N-1`，保证覆盖全部原始行、互斥且无重复；`unique + duplicate == len(inlier)+len(outlier) == N`。
- `normal` 形状 `(3,)` 且有限、单位范数；`plane` 形状 `(4,)` 且有限、前三个分量与 `normal` 一致；`rms_m` 有限非负；内点数 ≥3、独立点数 ≥3。

`valid=False` 时检查：

- `failure_reason` / `failure_detail` 为字符串且属于当前算法合法映射：
  - `insufficient_points` ↔ `fewer_than_three_points`
  - `duplicate_points` ↔ `all_points_coincident` / `insufficient_unique_points`
  - `collinear_points` ↔ `all_unique_points_collinear`
  - `no_consensus` ↔ `no_non_degenerate_sample`
  - `degenerate_consensus` ↔ `inliers_collinear` / `final_unique_inliers_collinear`
- 失败契约：`plane is None`、`normal is None`、`rms_m is None`、内点为空、外点精确为 `0..N-1`。
- `unique + duplicate == len(outlier_indices) == N`；计数字段整数非负。
- 失败类型数量约束：
  - `insufficient_points`：`N < 3`，`degenerate_sample_count == 0`；`N=0` 时唯一点数必为 0，`N>0` 时唯一点数在 `[1, N]`。
  - `duplicate_points`：`N ≥ 3`，`degenerate_sample_count == 0`；`all_points_coincident` 要求 `unique_point_count == 1`，`insufficient_unique_points` 要求 `unique_point_count == 2`。
  - `collinear_points`：`unique_point_count ≥ 3`、`N ≥ 3`、`degenerate_sample_count == 0`。
  - `no_consensus` / `degenerate_consensus`：`unique_point_count ≥ 3`、`N ≥ 3`，`degenerate_sample_count` 非负整数。

两个验收反例因此被拒绝：`valid=True` + `failure_reason="no_consensus"` 违反空原因；两点失败输出 `unique_point_count=99` 违反 `unique + duplicate == N` 及 `unique ≤ N`。

### 2. EstimateObjectGeometryFromPointsSkill.check 修复

仅利用现有输出字段建立一致性关系（不重新执行 PCA）：

- 类型/整数：`valid`、`geometry_reliable`、`orientation_ambiguous` 为布尔；`rank`、`numerical_rank`、`effective_rank` 非负整数，`independent_point_count` 正整数；`rank == numerical_rank`，`numerical_rank ≤ 3`，`effective_rank == min(numerical_rank, min(3, independent_point_count-1))`。
- 数值域：`relative_thickness ∈ [0,1]`，`0 < relative_thickness_floor < 1`，`rms_thickness_m ≥ 0` 有限；`relative_thickness > 0` 时 `rms_thickness_m > 0`。
- 分辨率/最小可观测厚度：
  - 提供 `measurement_resolution_m` 时必须为有限正数，且 `min_observable_thickness_m == measurement_resolution_m`。
  - 未提供分辨率时利用恒等式 `rms_thickness_m · relative_thickness_floor == relative_thickness · min_observable_thickness_m`（来自 `rms=s3/√N`、`min_observable=floor·s1/√N`、`relative=s3/s1`）及 `rms>0 ⇒ min_observable>0` 检查一致性（相对容差 1e-9）。
- 几何字段：`dimensions_m` 形状 `(3,)`、有限且非负；旋转矩阵满足 SO(3) 且与四元数（形状 `(4,)`、有限、单位范数）一致；`orientation_ambiguous` 为真。
- 枚举：`failure_reason ∈ {"", rank_deficient, thickness_below_numerical_floor, thickness_below_measurement_resolution}`；`degeneracy_type ∈ {none, coincident, collinear, coplanar}`；`thickness_observability ∈ {below_numerical_floor, below_measurement_resolution, degenerate_rank, above_measurement_resolution, above_numerical_floor}`；且 `geometry_reliable == valid`。
- `valid=True`：`effective_rank == 3`、`degeneracy_type == "none"`、`failure_reason == ""`；`relative_thickness > relative_thickness_floor`（严格大于，与核心算法 `<= floor` 即退化镜像）；提供分辨率时 `dimensions_m[2] > measurement_resolution_m`（严格大于，与核心算法 `<= resolution` 即退化镜像）；`thickness_observability` 在无分辨率时必为 `above_numerical_floor`，有分辨率时必为 `above_measurement_resolution`。
- `valid=False`：`failure_reason` 非空、`degeneracy_type` 非 `none`，按算法优先级检查：
  1. `rank_deficient` ⇔ `effective_rank` 为 0/1/2，且退化类型精确映射 `0→coincident`、`1→collinear`、`2→coplanar`；可观测性必为 `degenerate_rank`。
  2. `thickness_below_numerical_floor`：`effective_rank == 3`、`relative_thickness <= relative_thickness_floor`、退化类型为 `collinear`/`coplanar`、可观测性 `below_numerical_floor`；即使同时提供分辨率也按该优先级接受。
  3. `thickness_below_measurement_resolution`：`effective_rank == 3`、`relative_thickness > relative_thickness_floor`、已提供正分辨率、`dimensions_m[2] <= measurement_resolution_m`；退化类型按核心算法同一优先级由输出维度确定：`dims[0] <= res → coincident`，否则 `dims[1] <= res → collinear`，否则 `coplanar`；可观测性必为 `below_measurement_resolution`。

两个几何验收反例因此被拒绝：`valid=True` + `relative_thickness=0` 违反 `relative_thickness > floor`；`valid=True` + `measurement_resolution_m > dimensions_m[2]` 违反 `dimensions_m[2] > resolution`。

### 3. 边界与兼容性

- 浮点边界直接镜像核心算法的 `<=` 退化条件：`relative_thickness` 等于或略低于 `floor` 时必须是 `thickness_below_numerical_floor`；略高于 `floor` 才可为 `valid=True`。`dimensions_m[2]` 等于或略高于分辨率时为 `thickness_below_measurement_resolution`；略低于分辨率才可为 `valid=True`。使用 `np.nextafter` 做相邻浮点边界测试并通过。
- 正常算法输出（有效盒/旋转盒/球/圆柱/薄板/大偏移/不同尺度、共面/共线/重合/噪声退化、分辨率退化，以及平面分割有效/重复点/空/1点/2点/全重合/两独立点/共线）全部通过新检查（单元测试与实际内核遍历验证）。
- 独立验收要求的三态区分保持：
  - 正常有效：`status=success, valid=true, verification.all_checks_passed=true`；
  - 正常算法判定几何无效：`status=success, valid=false, verification.all_checks_passed=true`；
  - 验证器发现输出错误：`status=verification_failed, verification.passed=true` 但 `checks["geometry"]=false`。
- 不修改模型解析、PCA/RANSAC 核心算法、`BaseSkill`、MCP 公共接口、`RobotAdapter` 或技能契约；既有测试文件与历史报告未改动。

## 三、测试与验证摘要

- 修改前反例证据：[logs/before_counterexamples.txt](logs/before_counterexamples.txt)。
- 修改后反例证据：[logs/after_counterexamples.txt](logs/after_counterexamples.txt)：4 项均 `check=False, geometry=False, all_checks_passed=False`。
- 新增测试：
  - `tests/unit/test_geometry_verify_consistency.py`（15 项）：4 反例、正常有效/退化、数值阈值相等/略高/略低（含 `np.nextafter`）、重复点计数与索引不一致、非法失败原因/诊断组合、完整 `SkillExecutor` 链返回 `verification_failed`。
  - `tests/integration/test_geometry_verify_mcp_batch1_2.py`（3 项）：真实 MCP stdio 默认服务器正常有效/退化结果；测试专用 fault server 通过真实 stdio 注入 8 类错误输出并验证 `verification_failed` 与 ExecutionTrace 一致；验证失败/执行失败/正常几何无效三种状态区分。
  - `tests/integration/verify_fault_server_batch1_2.py`：仅测试用的 stdio fault server；按 `frame_id` 测试标记注入错误，未修改产品服务器。
- 隔离副本完整回归：单元 531（通过 527、跳过 4）、集成 425（通过 420、跳过 5）、LLM-MCP 215 通过，全部退出码 0；合计运行 1171、通过 1162、跳过 9、失败/错误 0。详见 [test_report.md](test_report.md)。
- 隔离可选环境（SciPy 1.18.1、MuJoCo 4.1.0）实际执行 Batch 1.1 + Batch 1.2 共 71 项新增测试全部通过；其中可选 SciPy/MuJoCo 对照 10 项全部实际执行通过。
- 兼容性：78 技能、L1/L2/L3=28/46/4、9 MCP 工具及 inputSchema、公开签名、71 个 legacy 技能元数据哈希均不变，详见 [compatibility_report.md](compatibility_report.md)。

## 四、边界声明

本批只解决 Batch 1.2 指定最小范围，不宣布冻结或进入 Batch 2；未修改历史测试/报告，未执行 Git commit/push。剩余限制见 [remaining_issues.md](remaining_issues.md)，等待智能体 2 独立验收。