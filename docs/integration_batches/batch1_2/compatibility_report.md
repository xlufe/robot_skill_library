# Batch 1.2 兼容性报告

对照证据见 [logs/compatibility_check.txt](logs/compatibility_check.txt)。

## 1. 技能与契约

| 核对项 | Batch 1.1 末状态 | Batch 1.2 当前 | 结果 |
|---|---:|---:|---|
| 注册技能总数 | 78 | 78 | 不变 |
| L1 / L2 / L3 | 28 / 46 / 4 | 28 / 46 / 4 | 不变 |
| skill_id 集合 | 78 | 78 | 与 Batch 1 快照完全一致 |
| MCP 工具数及名称 | 9 | 9 | 完全一致 |
| MCP 工具 inputSchema | 基线与 Batch 1 快照一致 | 与 Batch 1 快照一致 | 未变 |
| 71 个 legacy 技能元数据哈希 | 一致 | 一致 | 未变 |
| `perception.segment_plane` 输出契约 | 12 个输出字段 | 12 个输出字段，名称不变 | 未变 |
| `perception.estimate_object_geometry_from_points` 输出契约 | 27 个输出字段 | 27 个输出字段，名称不变 | 未变 |
| `RobotAdapter` / `RobotModel` / `JointModel` / `Pose` 公开签名 | 基线 | 与 Batch 1 快照完全一致 | 未变 |

- 本批仅修改 `skills/perception/geometry.py` 中的 `check` 私有实现与辅助函数，未改动任何 `build_metadata`、`parameter_specs`、输入/输出字段名、类型、单位或语义，也未修改 `core/`、`runtime/`、`common/pointcloud/processing.py`、`runtime/robot_models/`、`robot_skill_mcp/`。当前元数据相对 Batch 1 快照的差异仍只有 Batch 1.1 已确认的 `perception.segment_plane` 与 `perception.estimate_object_geometry_from_points` 两项，字段集合与 Batch 1.1 报告一致。
- `skill_id`、技能层级、依赖关系、MCP 9 个工具公共协议、JSON codec、provenance 语义均未改变。
- `pyproject.toml` 未修改，运行依赖仍为 NumPy/PyYAML；SciPy/MuJoCo 仅隔离测试环境使用，无新增运行时依赖。

## 2. 行为兼容性

- **正常有效输出**：`SegmentPlaneSkill` 与 `EstimateObjectGeometryFromPointsSkill` 对真实算法输出保持 `status=success`、`verification.all_checks_passed()=true`。
- **正常退化输出**：空/1/2 点、全重合、仅两独立点、唯一独立点共线、共面/共线/重合点云、数值底噪退化、分辨率不可分辨薄层等真实退化结果均通过新检查，仍保持 `status=success` 且 `valid=false`，失败原因、失败细节与诊断字段语义不变。
- **严格化范围**：仅当输出字段之间违反当前算法契约时 `check` 返回 False，`BaseSkill.run` 通过既有 `all_checks_passed()` 置为 `verification_failed`；四个独立验收反例从修改前误通过变为被拦截。
- **既有测试**：未修改、删除或降低任何既有测试要求；`tests/unit/test_pointcloud_processing.py`、`tests/unit/test_pointcloud_object_geometry.py`、`tests/unit/test_pca_degeneracy.py`、`tests/unit/test_segment_plane_duplicates.py`、`tests/integration/test_perception_geometry_contract.py`、`tests/integration/test_mcp_new_skills.py`、`tests/integration/test_perception_mcp_batch1_1.py` 等全部按原断言通过。
- **公共执行机制**：未修改 `BaseSkill`、`VerificationInfo`、`SkillExecutor`、`SkillService` 或 MCP server；仅 `_GeometrySkill.verify` 调用的两个技能 `check` 更严格。对缺失/类型异常字段，`check` 捕获常见异常返回 False，仍由执行链归一为 `verification_failed`。

## 3. 历史与范围保护

- 未修改历史测试、历史实验记录及 `docs/integration_batches/batch1/`、`docs/integration_batches/batch1_1/` 报告。
- 未进入 Batch 2，未新增技能，未更改公共 MCP 接口或 `RobotAdapter`，未执行 Git commit/push/历史重置。