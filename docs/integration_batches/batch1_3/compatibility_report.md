# Batch 1.3 兼容性报告

对照证据：[logs/compatibility_check.txt](logs/compatibility_check.txt)。

| 核对项 | 基线/Batch 1 快照 | Batch 1.3 当前 | 结果 |
|---|---:|---:|---|
| 注册技能总数 | 78 | 78 | 不变 |
| L1 / L2 / L3 | 28 / 46 / 4 | 28 / 46 / 4 | 不变 |
| skill_id 集合 | 78 | 78 | 与 Batch 1 快照一致 |
| MCP 工具数及名称 | 9 | 9 | 一致 |
| MCP 工具 `inputSchema` | 基线 | 与 Batch 1 快照一致 | 未修改公共接口 |
| `RobotAdapter`/`RobotModel`/`JointModel`/`Pose` 公开签名 | 基线 | 与 Batch 1 快照一致 | 未修改 |
| 71 个 legacy 技能元数据哈希 | 基线 | 一致 | 未变 |
| 相对 Batch 1 快照的元数据差异 | Batch 1.1 两项 | 仍只有 `perception.segment_plane`（12 输出）与 `perception.estimate_object_geometry_from_points`（27 输出） | Batch 1.3 未改元数据与字段 |

其他兼容性说明：

- 本批仅修改 `skills/perception/geometry.py` 中 `EstimateObjectGeometryFromPointsSkill.check` 的数值一致性判断（RMS 上界容差与特征值降序检查）及私有常量 `_FLOAT_EPS`；未修改任何元数据、输入/输出字段、类型、单位、成功判据或算法核心。
- 正常有效输出保持 `status=success, valid=true, all_checks_passed=true`；正常退化输出（包括本批修复的共面三点及 1000 组随机共面/近共面点云）恢复为 `status=success, valid=false, all_checks_passed=true`，不再误报 `verification_failed`。
- 异常输出（逆序特征值、V1 零厚度、V2 RMS 矛盾、V3 特征值全零、历史 Batch 1.2 四个反例）仍被拒绝为 `verification_failed`；`RMS=100 m` 异常不受新容差影响被继续拦截。
- 既有测试断言未修改或弱化，所有历史批次新增测试与既有完整回归均通过；未修改 `BaseSkill`、`SkillExecutor`、`SkillService`、`robot_skill_mcp`、`runtime/`、`core/`、`common/pointcloud/processing.py`。
- `pyproject.toml` 未修改，核心依赖仍只有 NumPy/PyYAML；SciPy/MuJoCo 仅隔离测试环境使用，无新增运行时依赖。
- 未修改历史 `docs/integration_batches/batch1/`、`batch1_1/`、`batch1_2/` 文件与日志；V1/V2/V3 证据仅原样复制归档到本批 `logs/`。