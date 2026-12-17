# Batch 1.1 整改实施报告

本批不新增技能，只完成第一批技能融合后的补充整改。对象为 `common/pointcloud/processing.py`、`skills/perception/geometry.py` 及相关验证与报告；未修改解析器行为，未新增运行时依赖，未进行 Git commit/push/历史重置。工作树中已有的他人修改和第一批历史记录保留。

## 一、基线实际核对

按当前工程实际执行（Python 3.12.0，NumPy 2.2.4）：

| 项目 | 实测值 | 与上一批预期 |
|---|---:|---|
| 注册技能总数 | 78 | 一致 |
| L1 / L2 / L3 | 28 / 46 / 4 | 一致 |
| MCP 工具数 | 9 | 一致 |
| 单元测试 | 472 通过，退出码 0 | 一致 |
| 集成测试 | 413 通过，退出码 0 | 一致 |
| LLM-MCP 离线回归 | 215 通过，退出码 0 | 一致 |
| 合计 | 1100 通过 | 一致 |

基线原始输出见 [logs/baseline_unit.txt](logs/baseline_unit.txt)、[logs/baseline_integration.txt](logs/baseline_integration.txt)、[logs/baseline_llm_mcp.txt](logs/baseline_llm_mcp.txt)。基线 LLM 回归在工作区运行时会改写 `llm_mcp_experiments/_runs/` 下 6 个历史文件，已用 `git restore --source=HEAD` 恢复并与 HEAD 内容哈希核对；最终完整回归在隔离副本执行。

## 二、任务 1：PCA 几何估计退化判断

### 复现的问题

原实现 `rank = np.linalg.matrix_rank(x); valid = rank == 3` 确实存在以下可复现实例（证据见 [logs/before_after_pca_ransac.txt](logs/before_after_pca_ransac.txt)）：

1. 1 m 平面叠加 1e-9 m 深度噪声时，旧实现 `rank=3, valid=True`，把数值噪声厚度当作三维物体。
2. 直线叠加 1e-9 m 扰动时，旧实现 `rank=3, valid=True`，无法识别近似共线。
3. 全部点重合但坐标含非二进制精确值时（如 `[1.5, -2, 0.3]`），去均值舍入产生 1.7e-16 奇异值，旧 `matrix_rank` 返回 `rank=1`，属于数值舍入假象。
4. 原实现没有区分独立点数与仿射秩上限，也没有可观测厚度、数值退化/几何退化类型和分辨率参数。

### 整改算法

保留原 PCA、总体协方差、特征值分解和 OBB 构造，另外对去中心坐标 `X` 做 SVD：

- 数值秩使用相对容差与坐标舍入绝对容差：`tol = max(max(N,3)·eps·s1, max(N,3)·eps·√N·max|p|)`。前者防止相对比例误判，后者使大坐标平移/重合点的去均值舍入不会伪造正秩，并保持尺度不变。
- 独立点数取精确去重数量 `N_unique`，仿射秩上限 `min(3, N_unique-1)`；`effective_rank = min(numerical_rank, affine_rank_cap)`。因此 3 个非共线点最多为 2，全部重合为 0。
- 相对厚度 `relative_thickness = s3/s1`（等价于 `√(λmin/λmax)`），平移/尺度无关。双精度二阶矩底噪为 `relative_thickness_floor = √(max(N,3)·eps)`；低于该底噪时按形状归为 `collinear` 或 `coplanar`，对应 `thickness_below_numerical_floor`。
- 可选参数 `measurement_resolution_m`（米，仅调用方提供时生效）：若 `dimensions_m[2] <= measurement_resolution_m`，按可见维度归为 `coincident/collinear/coplanar`，原因 `thickness_below_measurement_resolution`。未提供时不假设传感器噪声，不使用固定米制阈值。
- 输出保留全部原字段，新增 `numerical_rank`、`effective_rank`、`independent_point_count`、`relative_thickness`、`rms_thickness_m`、`relative_thickness_floor`、`degeneracy_type`、`geometry_reliable`、`measurement_resolution_m`、`min_observable_thickness_m`、`thickness_observability`。
- `valid` 语义调整为“有效秩为 3 且无几何退化”；原有 `rank` 保留数值秩含义。薄板在真实厚度高于数值底噪/给定分辨率时保持 `valid=True`。

结果：3 点非共线、精确共面、共线、重合仍返回 `valid=false`；1e-9 噪声平面/扰动直线由旧 `valid=True` 变为 `valid=false`（`coplanar`/`collinear`，`thickness_below_numerical_floor`）；1e-6 噪声平面在未给分辨率时保持薄三维观测，给 1e-4 m 分辨率时变为 `valid=false`（`thickness_below_measurement_resolution`）；1×1×1e-3 m 薄板在无分辨率及 1e-4 m 分辨率下有效，在 1e-2 m 分辨率下无效；大坐标偏移 1e6 m 的 0.1×0.05×0.02 m 盒 8 个点仍有效，尺寸误差 < 2e-10 m；三种尺度相对厚度一致。

## 三、任务 2：RANSAC 重复点处理

### 复现的问题

原 `segment_plane` 只要 `len(np.unique(p, axis=0)) != len(p)` 就整个拒绝并返回 `duplicate_points`。实测：10000 点中仅 1 组重复点、10%/50%/90% 重复率的平面点云，旧实现均返回 `valid=false, failure_reason="duplicate_points"`；而有效平面本来完全可以拟合。全部点重合、仅两个独立点仍应失败。

### 整改算法

- 先建唯一坐标集 `np.unique(p, axis=0)`，记录 `unique_point_count`、`duplicate_point_count`。
- **采样**：只在唯一坐标集上无放回随机取三点；三点叉积退化（近共线）时跳过本轮并累计 `degenerate_sample_count`，继续后续迭代。
- **评分**：只在唯一坐标集上统计内点数和残差平方和，重复坐标不按副本数量放大共识分数，避免“重复离群点”或“大量重复内点”造成选择偏置。
- **重拟合**：对唯一共识集做 SVD 平面重拟合，重复副本不改变平面方向与偏置。
- **最终残差与索引**：用最终平面在**全部原始输入点**上计算残差、掩码、`rms_m` 和 `inlier_indices/outlier_indices`。由于同一坐标的所有副本残差相同，分区完整互补且全部对应原始行。重复点只影响原始内点 RMS 的等权统计（与返回索引语义一致），不影响拟合/选面。
- 失败兼容：`len(p)<3` → `insufficient_points`；唯一独立点不足 3 → 保留 `failure_reason="duplicate_points"`，新增 `failure_detail` 区分 `all_points_coincident`（1 个独立点）与 `insufficient_unique_points`（2 个独立点）；唯一独立点共线 → `collinear_points`；无共识/退化共识保持原原因。新增输出字段：`failure_detail`、`unique_point_count`、`duplicate_point_count`、`degenerate_sample_count`。
- 随机数发生器仍为 `np.random.default_rng(seed)`，相同输入、参数和种子可复现；唯一点集排序确定，输入打乱不改变几何解，仅索引随原始行重映射。
- 平面没有桌面/地面语义，结果只描述拟合平面。

实测结果见 [logs/numerical_validation_with_optional.json](logs/numerical_validation_with_optional.json) 的 `ransac` 段及 [logs/before_after_pca_ransac.txt](logs/before_after_pca_ransac.txt)：10000 点（1 重复）`valid=true, unique=9999, dup=1, inliers=10000`；10%/50%/90% 重复率均 `valid=true`，平面参数与去重后一致（误差 1e-15 量级）；500 份重复离群点不压制 30 点主平面；全部重合/两个独立点仍失败并区分 detail。

## 四、任务 3：SciPy 可选后端验证

- SciPy 未加入 `pyproject.toml` 核心依赖；仅在调用方显式 `backend="scipy"` 时导入 `scipy.spatial.cKDTree`；缺失时抛 `ValidationError`，不回退。
- 原 SciPy 路径通过丢弃查询结果的第 1 列假设其为自己。现改为按行索引显式排除自身（`idx == row_index` 置 inf 后排序取 k 个），与 NumPy 后端“排除自身索引、包含同坐标其他副本”的规则严格一致，重复点和等距邻居不再依赖查询返回顺序。
- 在隔离临时目录（`pip install --no-deps --target ... scipy==1.18.1`）实跑 100/1000/10000 点、重复点、等距网格、全重合和阈值边界用例：两后端平均距离最大绝对差 ≤ 4.44e-16 m，阈值差 ≤ 1.11e-16，保留索引/掩码/输出点云完全一致；与独立暴力计算误差为 0。10000 点耗时 NumPy 1.80 s、SciPy 0.018 s，tracemalloc 峰值 14.8 MB / 2.6 MB。该环境只作为测试隔离路径，不作为 Library 运行依赖。

## 五、任务 4：机器人模型解析独立数值验证

本次未发现解析器需要修改的数值错误，也未扩大声明支持范围；重点是补充独立数学矩阵对照与 MuJoCo 对照：

- URDF：构造含连续固定关节、非零 RPY、非坐标轴旋转轴 revolute、prismatic、链尾固定工具偏移、分支、限位与速度的链；测试内用基础旋转矩阵/齐次矩阵独立构造参考结果。5 组构型最大位置误差 8.89e-17 m，最大旋转角误差 3.14e-16 rad，Jacobian 中心差分最大误差 2.01e-10；关节名称/顺序/类型/轴/限位/速度/末端偏移均核对。
- MJCF：独立构造 `base↔world` 两种基座参考、默认 degree、显式 degree、radian、`eulerseq="zyx"`、quat wxyz→xyzw、axisangle、非零 `body.pos`/旋转、非零 `joint.pos` 锚点、多层 body 嵌套、hinge+slide 混合、固定末端偏移、非单位世界基座变换；全部与独立矩阵公式一致（位置 ≤ 2.5e-16 m，旋转 ≤ 4.1e-16 rad）。
- MuJoCo 4.1.0（含 `mujoco-core`）仅安装在隔离临时目录，通过 `PYTHONPATH` 运行测试。对比时按关节名映射 qpos、取同一 body 参考点，基座相对位姿由 `T_world_base^-1 @ T_world_ee` 与 Library FK 在同坐标系比较；旋转误差用矩阵相对旋转与四元数 `|dot|` 两路处理 `q/-q` 等号。4 个有效模型 × 5 组构型最大位置误差 ≤ 3.78e-16 m，平均位置误差 ≤ 2.29e-16 m，最大旋转误差 ≤ 5.98e-16 rad，Jacobian 相对 MuJoCo 误差 ≤ 1.22e-15，中心差分误差 ≤ 2.63e-10。MuJoCo 不是 Library 运行时依赖。

## 六、任务 5：MCP 调用及验证机制复核

- 通过真实本地 MCP stdio 子进程核对 7 个技能：`list_skills`/`search_skills` 可发现；compact 与 full 元数据的输入参数（类型、必填、单位、默认、语义）和输出（类型、语义）一致；7 个技能的数值输出与独立公式/直接内核一致；输出可 JSON 序列化；输入参数单位包装与非法输入解码正确；`status=success + valid=false` 与 `status=failed + VALIDATION_ERROR` 区分；trace 记录输入、输出、异常；provenance 为 `computation`，offline 不连接 Mock 硬件、不回退 Mock。
- 验证链核对：`_GeometrySkill.verify` 计算 `checks` 字典并返回 `VerificationInfo(True, checks)`；`BaseSkill.run` 调用 `verification.all_checks_passed()`（`passed and all(checks.values())`）决定 `SUCCESS` 或 `VERIFICATION_FAILED`。已补充 `ProjectPointsSkill` 的深度形状/索引对齐检查、`SegmentPlaneSkill` 的失败 detail 与计数一致性检查、几何估计技能的新诊断字段一致性检查。
- 新增测试专用服务器 `tests/integration/corrupt_geometry_server.py`，对 7 个技能分别注入单一输出破坏（负深度、点数不对齐、计数清零、掩码反转、法向清零、旋转矩阵清零等）。通过真实 stdio 调用时 7 项全部返回 `status=verification_failed`、`verification.passed=true` 但对应 `checks[...] = false`、trace 同步记录 `verification_failed`/`verify: failed`/输入输出。这直接证明不是仅凭 `VerificationInfo` 第一个参数判断，错误输出会被实际拦截。
- 保留 `core/skill.py`、`runtime`、MCP 工具与 JSON codec 实现不变。

## 七、交付与边界

- 测试：最终完整回归（隔离副本、主环境无 SciPy/MuJoCo）单元 516（跳过 4）、集成 422（跳过 5）、LLM-MCP 215，全部退出码 0；9 项可选依赖测试在隔离环境全部实际运行通过（新增 53 项测试在隔离环境 53/53 通过）。详见 [test_report.md](test_report.md)。
- 兼容性：78 个技能 ID 与 L1/L2/L3 分布不变；MCP 9 工具 inputSchema 不变；RobotAdapter/RobotModel/JointModel/Pose 公开签名不变；71 个旧技能元数据哈希不变；仅 `perception.segment_plane` 与 `perception.estimate_object_geometry_from_points` 元数据契约增加字段/可选参数，详见 [compatibility_report.md](compatibility_report.md)。
- 本批未完成/未执行项、环境依赖和残余风险见 [remaining_issues.md](remaining_issues.md)。
- 本报告只说明已完成的整改与自检，不自行宣布独立验收通过，不冻结第一批，不开展第二批，等待智能体 2 独立验收。