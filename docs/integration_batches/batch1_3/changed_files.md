# Batch 1.3 变更文件清单

## 业务代码修改

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `skills/perception/geometry.py` | 修改 | ① 在 `EstimateObjectGeometryFromPointsSkill._check()` 中保留 `RMS <= dimensions_m[2]/2` 约束，但将绝对容差改为基于整体几何尺度 `max(max(dimensions_m), ||centroid_m||, sqrt(trace(Σ)))` 与机器精度 `128·eps` 推导，叠加原有 `1e-9` 相对容差，修复接近零厚度正常退化点云误拒；② 新增 `λ1 >= λ2 >= λ3 >= 0` 相邻特征值降序检查（按每对量级使用 `128·eps` 容差），保留形状/有限/非负/迹一致性检查；③ 新增私有常量 `_FLOAT_EPS`。未修改元数据、输入/输出契约、技能 ID 或 PCA/SVD 核心算法 |

## 新增测试

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `tests/unit/test_geometry_verify_batch1_3.py` | 新增 | 6 项单元测试：验收共面三点样本、1000 组随机点云回归（厚度系数 0/1e-12/1e-6/1）、多尺度/偏移/随机旋转/共线/共面/重合退化云、RMS=100 m 异常仍拦截、特征值排序（逆序/相邻交换/相等/接近相等/零/退化/不同数量级）、逆序特征值完整 SkillExecutor 链拦截 |
| `tests/integration/test_geometry_verify_mcp_batch1_3.py` | 新增 | 2 项真实 MCP stdio 测试：默认服务器三个共面点返回 `success + valid=false` 且 trace 一致；故障服务器逆序特征值及历史七个反例（Batch 1.2 四个 + V1/V2/V3）均返回 `verification_failed` 且 ExecutionTrace 与最终状态一致 |
| `tests/integration/verify_fault_server_batch1_3.py` | 新增 | 仅测试用 MCP stdio fault server，复用 Batch 1.2/V1-V3 既有故障注入并增加特征值逆序标记；未修改产品服务器 |

## 新增文档与日志

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `docs/integration_batches/batch1_3/implementation_report.md` | 新增 | 整改实施报告 |
| `docs/integration_batches/batch1_3/changed_files.md` | 新增 | 本清单 |
| `docs/integration_batches/batch1_3/test_report.md` | 新增 | 测试命令、环境、数量、结果、退出码 |
| `docs/integration_batches/batch1_3/compatibility_report.md` | 新增 | 技能/MCP/公共接口/行为兼容性核对 |
| `docs/integration_batches/batch1_3/numerical_validation.md` | 新增 | 数值容差推导、随机回归、特征值排序与 MCP 验证结果 |
| `docs/integration_batches/batch1_3/remaining_issues.md` | 新增 | 残余限制与未执行项 |
| `docs/integration_batches/batch1_3/logs/before_false_reject_and_eigen_order.txt` | 新增 | 整改前正常共面点误拒与逆序特征值误通过复现证据（来自整改前隔离副本实际执行） |
| `docs/integration_batches/batch1_3/logs/after_false_reject_and_eigen_order.txt` | 新增 | 整改后三点样本通过、逆序特征值与 V1/V2/V3 拦截、1000 组随机回归 0 误拒证据 |
| `docs/integration_batches/batch1_3/logs/tolerance_derivation.txt` | 新增 | 验收三点样本的 spatial_scale、绝对/相对容差与超出量数值推导证据 |
| `docs/integration_batches/batch1_3/logs/worst_violation_ratio.txt` | 新增 | 648 组多尺度/偏移/点数/厚度系数输出最大正向违反量与 `128·eps` 裕量测量 |
| `docs/integration_batches/batch1_3/logs/archive_batch1_2_before_counterexamples_v1_v3.txt` | 新增（由 batch1_2 原样复制） | 归档 V1/V2/V3 整改前证据；原文件保留 |
| `docs/integration_batches/batch1_3/logs/archive_batch1_2_after_counterexamples_v1_v3.txt` | 新增（由 batch1_2 原样复制） | 归档 V1/V2/V3 整改后证据；原文件保留 |
| `docs/integration_batches/batch1_3/logs/archive_batch1_2_v1_v3_new_tests.txt` | 新增（由 batch1_2 原样复制） | 归档 V1/V2/V3 新增测试日志 |
| `docs/integration_batches/batch1_3/logs/archive_batch1_2_v1_v3_full_unit.txt` | 新增（由 batch1_2 原样复制） | Batch 1.3 整改前基线：单元 535 原始日志 |
| `docs/integration_batches/batch1_3/logs/archive_batch1_2_v1_v3_full_integration.txt` | 新增（由 batch1_2 原样复制） | Batch 1.3 整改前基线：集成 426 原始日志 |
| `docs/integration_batches/batch1_3/logs/archive_batch1_2_v1_v3_full_llm_mcp.txt` | 新增（由 batch1_2 原样复制） | Batch 1.3 整改前基线：LLM-MCP 215 原始日志 |
| `docs/integration_batches/batch1_3/logs/full_unit.txt` | 新增 | 整改后隔离副本完整单元测试日志（541） |
| `docs/integration_batches/batch1_3/logs/full_integration.txt` | 新增 | 整改后隔离副本完整集成测试日志（428） |
| `docs/integration_batches/batch1_3/logs/full_llm_mcp.txt` | 新增 | 整改后隔离副本完整 LLM-MCP 回归日志（215） |
| `docs/integration_batches/batch1_3/logs/new_batch1_3_tests_plain.txt` | 新增 | Batch 1.3 新增测试主环境原始日志（8/8） |
| `docs/integration_batches/batch1_3/logs/new_all_batches_optional.txt` | 新增 | 隔离 SciPy/MuJoCo 环境执行各批次新增测试（84/84）原始日志 |
| `docs/integration_batches/batch1_3/logs/optional_scipy_mujoco_tests.txt` | 新增 | 隔离环境 SciPy/MuJoCo 专项测试（10/10）原始日志 |
| `docs/integration_batches/batch1_3/logs/compatibility_check.txt` | 新增 | 技能数/层级/MCP 工具/签名/元数据哈希核对输出 |

## 未修改/保留

- 未修改 `common/pointcloud/processing.py`（PCA/SVD/协方差核心算法）、`runtime/robot_models/`、`core/`、`runtime/`、`robot_skill_mcp/`、`pyproject.toml`、`RobotAdapter`、`BaseSkill`、`SkillExecutor`、公共接口或任何既有测试断言。
- 未修改/删除/覆盖 `docs/integration_batches/batch1/`、`docs/integration_batches/batch1_1/`、`docs/integration_batches/batch1_2/` 历史文件与日志；仅读取并从 `batch1_2/logs/` 复制证据到本批 `logs/`。
- 完整回归在隔离副本执行，`llm_mcp_experiments/_runs/` 历史数据保持完整未改写。
- 临时隔离副本与 SciPy/MuJoCo 安装目录位于系统 Temp，不属于工程文件；未执行 Git commit/push/历史重置。