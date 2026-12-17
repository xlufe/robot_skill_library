# Batch 1.2 变更文件清单

## 业务代码修改

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `skills/perception/geometry.py` | 修改 | 仅新增 `math` 导入、私有类型/数值/索引辅助函数，并重写 `SegmentPlaneSkill.check` 与 `EstimateObjectGeometryFromPointsSkill.check` 的输出内部一致性检查。未修改元数据、输入/输出契约、技能 ID 或任何核心算法 |

## 新增测试

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `tests/unit/test_geometry_verify_consistency.py` | 新增 | 15 项单元测试：4 个独立验收反例、正常有效/退化结果、数值阈值相等/略高/略低边界、重复点计数与索引数量不一致、合法失败原因与非法诊断组合、完整 `SkillExecutor` 链 `verification_failed` 验证 |
| `tests/integration/test_geometry_verify_mcp_batch1_2.py` | 新增 | 3 项真实 MCP stdio 协议测试：默认服务器正常有效/退化结果与 trace 一致；故障服务器错误注入拦截；执行失败、正常几何无效与验证失败的区分及 trace 状态一致性 |
| `tests/integration/verify_fault_server_batch1_2.py` | 新增 | 仅测试用的 MCP stdio fault server，通过 `frame_id` 测试标记对两个技能的 execute 输出注入内部不一致错误；未改变产品服务器或技能数 |

## 新增文档与日志

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `docs/integration_batches/batch1_2/implementation_report.md` | 新增 | 整改实施报告 |
| `docs/integration_batches/batch1_2/changed_files.md` | 新增 | 本清单 |
| `docs/integration_batches/batch1_2/test_report.md` | 新增 | 测试命令、环境、数量、结果、退出码 |
| `docs/integration_batches/batch1_2/compatibility_report.md` | 新增 | 技能/MCP/公共接口/行为兼容性核对 |
| `docs/integration_batches/batch1_2/remaining_issues.md` | 新增 | 残余限制与未执行项 |
| `docs/integration_batches/batch1_2/logs/before_counterexamples.txt` | 新增 | 整改前 4 个反例实际通过验证器的原始输出 |
| `docs/integration_batches/batch1_2/logs/after_counterexamples.txt` | 新增 | 整改后 4 个反例全部被拒绝的原始输出 |
| `docs/integration_batches/batch1_2/logs/pre_batch1_2_unit.txt` | 新增（由 batch1_1 final_unit.txt 原样复制） | Batch 1.2 整改前基线、单元测试原始输出（516，跳过 4） |
| `docs/integration_batches/batch1_2/logs/pre_batch1_2_integration.txt` | 新增（由 batch1_1 final_integration.txt 原样复制） | Batch 1.2 整改前基线、集成测试原始输出（422，跳过 5） |
| `docs/integration_batches/batch1_2/logs/pre_batch1_2_llm_mcp.txt` | 新增（由 batch1_1 final_llm_mcp.txt 原样复制） | Batch 1.2 整改前基线、LLM-MCP 回归原始输出（215） |
| `docs/integration_batches/batch1_2/logs/full_unit.txt` | 新增 | 整改后隔离副本完整单元测试原始输出 |
| `docs/integration_batches/batch1_2/logs/full_integration.txt` | 新增 | 整改后隔离副本完整集成测试原始输出 |
| `docs/integration_batches/batch1_2/logs/full_llm_mcp.txt` | 新增 | 整改后隔离副本完整 LLM-MCP 回归原始输出 |
| `docs/integration_batches/batch1_2/logs/new_batch1_1_tests_plain.txt` | 新增 | 主环境重新执行 Batch 1.1 新增测试（53，跳过 9）原始输出 |
| `docs/integration_batches/batch1_2/logs/new_batch1_2_tests_plain.txt` | 新增 | 主环境执行 Batch 1.2 新增测试（18）原始输出 |
| `docs/integration_batches/batch1_2/logs/new_batch1_1_and_1_2_tests_optional.txt` | 新增 | 隔离 SciPy/MuJoCo 环境执行 Batch 1.1 + 1.2 新增测试（71）原始输出 |
| `docs/integration_batches/batch1_2/logs/optional_scipy_mujoco_tests.txt` | 新增 | 隔离环境实际执行 SciPy 后端与 MuJoCo 对照测试（10）原始输出 |
| `docs/integration_batches/batch1_2/logs/compatibility_check.txt` | 新增 | 技能数/层级/MCP 工具/签名/元数据哈希核对原始输出 |

## 未修改

- 未修改 `common/pointcloud/processing.py`（PCA/RANSAC 核心算法）、`runtime/robot_models/`、`core/`、`runtime/`、`robot_skill_mcp/`、`pyproject.toml` 或其他技能。
- 未修改技能元数据、输入/输出字段名、78 个技能 ID、9 个 MCP 工具名称/inputSchema、`RobotAdapter`、`BaseSkill` 公共执行机制。
- 未修改、删除或覆盖任何历史测试及 `docs/integration_batches/batch1/`、`docs/integration_batches/batch1_1/` 历史报告。
- 临时隔离副本与临时 SciPy/MuJoCo 安装目录位于系统 `Temp`，不属于工程文件；未执行 Git commit/push/历史重置。