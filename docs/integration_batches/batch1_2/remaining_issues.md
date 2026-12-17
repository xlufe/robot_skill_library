# Batch 1.2 残余限制与未执行项

1. **验证器范围仍为输出内部一致性**：按本批要求未在 `verify` 中重新执行完整算法，也无法读取原始输入，因此只能检查当前输出字段之间是否满足核心算法契约；如果所有字段被整体改写为另一个内部自洽但物理上错误的合法输出，纯输出校验无法发现。正常算法判断与验证器拦截的边界已在单元/集成测试中明确区分。
2. **失败原因/细节映射为当前算法枚举白名单**：`_PLANE_FAILURE_DETAILS` 与几何 `failure_reason`/`degeneracy_type`/`thickness_observability` 集合与当前 PCA/RANSAC 实现一一对应；若未来核心算法新增失败原因或细节，必须同步更新验证器，否则新合法输出会被判为验证失败。本批未修改核心算法，因此当前枚举完备。
3. **数值底噪退化类型精度**：`thickness_below_numerical_floor` 仅约束 `degeneracy_type ∈ {collinear, coplanar}`；算法用未输出的 `s2/s1` 判别 collinear/coplanar，本批未从 `eigenvalues_m2` 反推该比值，以避免在零特征值/浮点边界引入额外算法重算；已验证正常退化输出全部通过。
4. **浮点兼容性边界**：`min_observable_thickness_m` 与 `rms_thickness_m` 的交叉关系使用相对容差 1e-9；阈值严格比较使用与核心算法一致的 `<=`/`>` 语义并用 `np.nextafter` 测过相邻浮点边界。测试覆盖尺度 1e-3～1e3、坐标偏移 1e6 等场景；未覆盖极端次正规数/接近浮点溢出的非现实坐标尺度。
5. **SegmentPlane `no_consensus` 数量约束**：只约束 `unique_point_count ≥ 3`、`total ≥ 3`、`degenerate_sample_count` 为非负整数，不强制 `degenerate_sample_count > 0`；当 `distance_threshold_m` 极小且浮点残差超过阈值时，非退化采样也可能产生小于 3 的共识而返回 `no_consensus`，强制正值会误拒绝合法输出。
6. **可选依赖环境**：主环境仍未安装 SciPy/MuJoCo，完整回归中对应 9 项保持 skipped 且未计入通过；隔离临时目录环境已实际执行新增 71 项及 SciPy/MuJoCo 专项 10 项并全部通过。这些依赖未加入核心依赖，若验收机缺失对应包仍应把相关用例视为跳过或以隔离环境日志复核。
7. **未执行项**：`tests/simulation` 无 `test_*.py`，不在本次完整回归命令范围内，未计入任何通过数；未接入真实硬件/传感器/仿真端到端，未进入 Batch 2。
8. **状态声明**：本批仅完成 Batch 1.2 最小范围整改与自检，未自行宣布冻结或验收通过，未执行 Git commit/push/历史重置，等待智能体 2 独立验收。