# Batch 1.1 变更文件清单

说明：以下“修改”指在工程原有文件（其中第一批新增模块在工作区处于未跟踪状态）上完成本批编辑；“新增”为本批新建文件。工作区开始前已有的其他修改未由本批改动。

## 业务代码修改

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `common/pointcloud/processing.py` | 修改 | PCA 退化判断改用 SVD 数值秩 + 坐标舍入容差、独立点仿射秩上限、相对厚度/数值底噪、可选 `measurement_resolution_m`、新增退化与可观测厚度诊断；`segment_plane` 支持部分重复点、唯一点采样/评分/重拟合、跳过退化采样、原始索引完整映射、`failure_detail` 与计数诊断；SciPy cKDTree 后端改为按行索引显式排除自身 |
| `skills/perception/geometry.py` | 修改 | 同步 `segment_plane` 与几何估计的 metadata 参数/输出/说明；`EstimateObjectGeometryFromPointsSkill` 增加 `measurement_resolution_m` 可选参数和诊断输出并强化 `check`；`SegmentPlaneSkill` 校验 `failure_detail` 与计数一致性；`ProjectPointsSkill.check` 增加深度维度/索引对齐检查 |
| `common/pointcloud/README.md` | 修改 | 更新点云算法边界、重复点权重策略、SciPy 自身排除规则与 PCA 诊断/分辨率语义 |
| `skills/perception/README.md` | 修改 | 更新两个变化技能的 L2 契约说明与可选分辨率/失败细节提示 |

## 新增测试

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `tests/unit/test_pca_degeneracy.py` | 新增 | 17 个 PCA 退化/尺度/偏移/薄板/球/圆柱/遮挡/分辨率/参数测试 |
| `tests/unit/test_segment_plane_duplicates.py` | 新增 | 11 个重复点、90% 重复率、全重合、两独立点、三点、共线混合、重复离群点、种子复现、去重一致性、原始索引完整性测试 |
| `tests/unit/test_scipy_backend.py` | 新增 | 5 个 SciPy 缺失显式失败 + 可选 cKDTree 数值路径/规模/重复/等距/阈值边界测试（缺依赖时显式 skip） |
| `tests/unit/test_robot_model_numeric.py` | 新增 | 11 个 URDF/MJCF 独立矩阵验证、限位/速度/四元数 wxyz→xyzw/euler/angle 单位/锚点/非单位基座/Jacobian FD/q 与 -q 误差测试 |
| `tests/integration/test_perception_mcp_batch1_1.py` | 新增 | 4 个真实 MCP stdio 协议测试：发现与 compact/full 元数据一致、7 技能数值与 trace、几何无效与执行失败区分/非法输入解码、破坏输出验证拦截 |
| `tests/integration/test_mjcf_mujoco_oracle.py` | 新增 | 5 个可选 MuJoCo 4.1.0 引擎对照测试（FK/Jacobian/多构型/多模型、q/-q 旋转误差；缺 MuJoCo 显式 skip） |
| `tests/integration/corrupt_geometry_server.py` | 新增 | 测试专用 MCP stdio 服务器，对 7 个技能注入单一输出破坏，验证 `verify`/`all_checks_passed`/`BaseSkill.run` 完整链拦截 |

## 新增文档、验证脚本与日志

| 文件 | 变更类型 | 原因 |
|---|---|---|
| `docs/integration_batches/batch1_1/validate_numeric.py` | 新增 | 可复现的 PCA/RANSAC/SciPy/URDF/MJCF/MuJoCo 数值取证脚本，输出 JSON |
| `docs/integration_batches/batch1_1/implementation_report.md` | 新增 | 整改实施报告 |
| `docs/integration_batches/batch1_1/algorithm_comparison.md` | 新增 | 修改前后算法、数学依据、范围与边界对照 |
| `docs/integration_batches/batch1_1/test_report.md` | 新增 | 测试命令、环境、数量、结果、退出码与证据索引 |
| `docs/integration_batches/batch1_1/numerical_validation.md` | 新增 | PCA/RANSAC/SciPy/URDF/MJCF/MuJoCo 实测数值结果 |
| `docs/integration_batches/batch1_1/compatibility_report.md` | 新增 | 技能/MCP/公共接口/行为兼容性核对 |
| `docs/integration_batches/batch1_1/remaining_issues.md` | 新增 | 未执行项、环境依赖与残余限制 |
| `docs/integration_batches/batch1_1/changed_files.md` | 新增 | 本清单 |
| `docs/integration_batches/batch1_1/logs/baseline_unit.txt` | 新增 | 修改前单元测试原始输出 |
| `docs/integration_batches/batch1_1/logs/baseline_integration.txt` | 新增 | 修改前集成测试原始输出 |
| `docs/integration_batches/batch1_1/logs/baseline_llm_mcp.txt` | 新增 | 修改前 LLM-MCP 回归原始输出 |
| `docs/integration_batches/batch1_1/logs/final_unit.txt` | 新增 | 隔离副本最终单元测试原始输出 |
| `docs/integration_batches/batch1_1/logs/final_integration.txt` | 新增 | 隔离副本最终集成测试原始输出 |
| `docs/integration_batches/batch1_1/logs/final_llm_mcp.txt` | 新增 | 隔离副本最终 LLM-MCP 回归原始输出 |
| `docs/integration_batches/batch1_1/logs/new_tests_plain_env.txt` | 新增 | 新增测试主环境原始输出 |
| `docs/integration_batches/batch1_1/logs/new_tests_optional_env.txt` | 新增 | 新增测试隔离 SciPy/MuJoCo 环境原始输出 |
| `docs/integration_batches/batch1_1/logs/numerical_validation_plain.json` | 新增 | 主环境数值验证 JSON（可选段 executed=false） |
| `docs/integration_batches/batch1_1/logs/numerical_validation_plain.err` | 新增 | 主环境验证 stderr（空） |
| `docs/integration_batches/batch1_1/logs/numerical_validation_with_optional.json` | 新增 | 隔离 SciPy/MuJoCo 环境数值验证 JSON |
| `docs/integration_batches/batch1_1/logs/numerical_validation_with_optional.err` | 新增 | 隔离环境验证 stderr（空） |
| `docs/integration_batches/batch1_1/logs/before_after_pca_ransac.txt` | 新增 | 修改前后 PCA/RANSAC 行为对照原始输出 |
| `docs/integration_batches/batch1_1/logs/compatibility_check.txt` | 新增 | 与第一批契约快照的兼容性核对原始输出 |

## 未修改

- 未修改 `core/`、`runtime/`（包括 `runtime/robot_models/urdf_parser.py`、`mjcf_parser.py`、`parser_types.py`）、`robot_skill_mcp/`、`workflows/`、`pyproject.toml`、其他技能模块、既有测试文件与第一批历史报告。
- 临时隔离副本、临时 SciPy/MuJoCo 安装目录位于系统 `Temp`，不属于工程文件。
- 基线运行临时改写的 `llm_mcp_experiments/_runs/unit_test_*` 6 个历史文件已恢复为 HEAD 内容，无净变更。
- 未执行 Git commit、push 或历史重置。