# Batch 1.1 兼容性报告

对照基准为当前工程第一批交付后的契约快照 `docs/integration_batches/batch1/contract-after.json`，按 `docs/integration_batches/batch1/verify_delivery.py` 的相同方法重新计算当前哈希/签名/tool inputSchema。原始对照输出见 [logs/compatibility_check.txt](logs/compatibility_check.txt)。

## 1. 技能注册与层级

| 核对项 | 基线 | 当前 | 结果 |
|---|---:|---:|---|
| 注册技能总数 | 78 | 78 | 不变 |
| L1 / L2 / L3 | 28 / 46 / 4 | 28 / 46 / 4 | 不变 |
| skill_id 集合 | 78 | 78 | 完全一致 |
| 原第一批 71 个技能元数据哈希 | 71 | 71 | 71/71 完全一致 |
| 元数据变更的技能 | — | 2 | 仅 `perception.segment_plane`、`perception.estimate_object_geometry_from_points` |
| MCP 工具数及 `inputSchema` | 9 | 9 | 完全一致 |

## 2. 公共接口与依赖

- `RobotAdapter`、`RobotModel`、`JointModel`、`Pose` 的公开方法与构造函数签名与基准快照完全一致（`signatures identical: True`）。
- `core/skill.py`、`core/skill_result.py`、`runtime/`、`robot_skill_mcp/service.py`、`codec.py`、`catalog.py`、`backends.py` 未修改；MCP 工具列表与语义不变。
- `pyproject.toml` 未修改，核心依赖仍为 `numpy>=1.24`、`PyYAML>=6.0`；未加入 SciPy 或 MuJoCo。SciPy 仍为调用方显式 `backend="scipy"` 时的可选导入，MuJoCo 仅存在于隔离测试环境。
- 其他 76 个技能实现、工作流、Mock 后端、Sandbox/仿真模块及历史 `docs/integration_batches/batch1/` 文件未修改。
- 工作区开始时已有的未冻结修改（`README.md`、`common/README.md`、`common/geometry/README.md`、`common/mathematics/skills.py`、`robot_skill_mcp/README.md`、`runtime/README.md`、`runtime/robot_models/README.md`、`skills/README.md`、`skills/__init__.py`、`skills/perception/__init__.py`、`skills/perception/skills.py`、`tests/README.md` 等）予以保留；本批未执行 Git commit/push/历史重置。

## 3. 行为变化与兼容性影响

### perception.estimate_object_geometry_from_points

- **保留**：全部原输出字段（`centroid_m`、`covariance_m2`、`eigenvalues_m2`、`relative_gaps`、`rotation_matrix`、`quaternion_xyzw`、`obb_center_m`、`dimensions_m`、`frame_id`、`method`、`rank`、`valid`、`failure_reason`、`orientation_ambiguous`、`ambiguity_reasons`、`continuous_ambiguity`）和 PCA/OBB 计算方式。
- **新增**：可选输入 `measurement_resolution_m`（默认 `None`，允许省略或显式 `null`；支持单位包装 `{value, unit:"m"}`）；新增输出 11 项诊断字段（数值秩/有效秩/独立点数/相对厚度/RMS 厚度/厚度底噪/退化类型/geometry_reliable/测量分辨率/最小可观测厚度/厚度可观测性）。
- **语义收窄（兼容性影响）**：`valid` 不再仅由 `rank==3` 决定，还要求有效秩为 3 且无几何退化。对带 1e-9 相对噪声的平面或扰动直线，旧版 `valid=true`，新版 `valid=false` 并给出 `thickness_below_numerical_floor`；提供过大的 `measurement_resolution_m` 时也会使旧版 `valid=true` 的薄板返回 `valid=false`（`thickness_below_measurement_resolution`）。对普通盒体、旋转盒、球、圆柱、合理薄板、大偏移小物体仍 `valid=true`。调用方若旧代码只检查 `valid`，在噪声平面场景会由误判变为明确失败，需要按新 `degeneracy_type`/`failure_reason` 处理。
- `rank` 保持数值矩阵秩含义（并修正全重合坐标舍入导致的 rank=1 假象为 0）；`continuous_ambiguity` 在几何无效/厚度退化时也报告 true（原公式仅覆盖数值秩/特征值间距），已有测试未检测该变化，球/圆柱/旋转盒行为保持。
- 既有测试 `test_pointcloud_object_geometry.py` 与 `test_perception_geometry_contract.py` 未修改且全部通过。

### perception.segment_plane

- **行为放宽**：包含部分重复点但仍有 ≥3 个非共线独立点的点云，从旧版一律 `valid=false, failure_reason="duplicate_points"` 变为可正常拟合；重复点不参与采样/评分/重拟合的加权，降低重复离群点/大量重复点偏置。
- **保留失败**：全部点重合、仅两个独立点仍 `valid=false, failure_reason="duplicate_points"`（原失败原因字符串保留）；新增 `failure_detail` 区分 `all_points_coincident` 与 `insufficient_unique_points`。共线、不足三点、无共识、退化共识继续失败并保留原失败原因前缀。
- **输出**：原字段全部保留；新增 `failure_detail`、`unique_point_count`、`duplicate_point_count`、`degenerate_sample_count`。`inlier_indices`/`outlier_indices` 仍严格对应原始输入行并完整互补；`rms_m` 仍为原始内点 RMS；随机种子行为可复现。
- 既有测试 `test_pointcloud_processing.py`、`test_perception_geometry_contract.py`、`test_mcp_new_skills.py` 未修改且全部通过（原全部重合测试仍断言 `duplicate_points` 并保持通过）。

### 其他七个几何技能与 MCP

- `remove_outliers`：SciPy 后端仅修正自身排除实现细节，输入/输出契约、字段、阈值规则不变；NumPy 默认后端不变。
- `project_points`、`unproject_pixels`、`voxel_downsample`、`pass_through_filter`：输入输出契约与数值行为不变；仅 `ProjectPointsSkill.check` 增加对 `depth_m` 一维/与 `indices` 对齐的验证（原内核输出已满足）。
- MCP 9 工具、JSON codec、provenance 语义不变；新增 MCP 集成测试确认原有示例输入输出与 `provenance.execution_source="computation"` 保持一致。

## 4. 未改变的分层与约束

- 未新增技能、未改变 L1/L2/L3 归属、未改变依赖关系、未把 LLM/SAM3/VLM/MuJoCo 耦合进核心库、未引入机器人专用硬编码或桌面语义。
- 未修改冻结的无关模块、历史实验记录与验收报告；未修改第二阶段 Sandbox。