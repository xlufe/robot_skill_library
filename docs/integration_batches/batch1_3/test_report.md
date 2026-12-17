# Batch 1.3 测试报告

## 环境

- Python 3.12.0，NumPy 2.2.4，Windows 11。
- 主环境无 SciPy、MuJoCo；`pyproject.toml` 未修改，无新增运行时依赖。
- 可选隔离环境复用临时目录 `rsl_b11_scipy`（SciPy 1.18.1）与 `rsl_b11_mujoco2`（MuJoCo 4.1.0 + mujoco-core 4.1.0），仅通过 `PYTHONPATH` 注入。
- 完整回归与新增测试在隔离副本 `C:/Users/lenovo/AppData/Local/Temp/rsl_b13_verify/robot_skill_library` 执行；`llm_mcp_experiments/_runs/` 历史数据保留在工作区未改写。

## 实际命令

完整回归（隔离副本，主环境）：

```powershell
python -X utf8 -B -m unittest discover -s tests/unit -t .
python -X utf8 -B -m unittest discover -s tests/integration -t .
python -X utf8 -B -m unittest discover -s llm_mcp_experiments -t .
```

Batch 1.3 新增测试（主环境）：

```powershell
python -X utf8 -B -m unittest -v tests.unit.test_geometry_verify_batch1_3 tests.integration.test_geometry_verify_mcp_batch1_3
```

隔离 SciPy/MuJoCo 环境（各批次新增测试及可选专项）：

```powershell
$env:PYTHONPATH="C:/Users/lenovo/AppData/Local/Temp/rsl_b11_scipy;C:/Users/lenovo/AppData/Local/Temp/rsl_b11_mujoco2"
python -X utf8 -B -m unittest -v tests.unit.test_pca_degeneracy tests.unit.test_segment_plane_duplicates tests.unit.test_scipy_backend tests.unit.test_robot_model_numeric tests.integration.test_perception_mcp_batch1_1 tests.integration.test_mjcf_mujoco_oracle tests.unit.test_geometry_verify_consistency tests.integration.test_geometry_verify_mcp_batch1_2 tests.unit.test_geometry_verify_extra_consistency tests.integration.test_geometry_verify_mcp_v1_v3 tests.unit.test_geometry_verify_batch1_3 tests.integration.test_geometry_verify_mcp_batch1_3
python -X utf8 -B -m unittest -v tests.unit.test_scipy_backend tests.integration.test_mjcf_mujoco_oracle
```

以上命令均设置 `PYTHONUTF8=1`、`PYTHONDONTWRITEBYTECODE=1`。

## 数量与结果

| 阶段 | 套件 | 发现/运行 | 通过 | 失败 | 错误 | 跳过 | 未执行 | 退出码 | 证据 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Batch 1.3 整改前基线 | tests/unit | 535 | 531 | 0 | 0 | 4 | 0 | 0 | logs/archive_batch1_2_v1_v3_full_unit.txt |
| Batch 1.3 整改前基线 | tests/integration | 426 | 421 | 0 | 0 | 5 | 0 | 0 | logs/archive_batch1_2_v1_v3_full_integration.txt |
| Batch 1.3 整改前基线 | llm_mcp_experiments | 215 | 215 | 0 | 0 | 0 | 0 | 0 | logs/archive_batch1_2_v1_v3_full_llm_mcp.txt |
| 整改后完整回归（主环境，隔离副本） | tests/unit | 541 | 537 | 0 | 0 | 4 | 0 | 0 | logs/full_unit.txt |
| 整改后完整回归（主环境，隔离副本） | tests/integration | 428 | 423 | 0 | 0 | 5 | 0 | 0 | logs/full_integration.txt |
| 整改后完整回归（主环境，隔离副本） | llm_mcp_experiments | 215 | 215 | 0 | 0 | 0 | 0 | 0 | logs/full_llm_mcp.txt |
| Batch 1.3 新增测试（主环境） | 2 个文件 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | logs/new_batch1_3_tests_plain.txt |
| 各批次新增测试（隔离可选环境） | 12 个文件 | 84 | 84 | 0 | 0 | 0 | 0 | 0 | logs/new_all_batches_optional.txt |
| 可选依赖专项（SciPy + MuJoCo，隔离环境） | 2 个文件 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | logs/optional_scipy_mujoco_tests.txt |

说明：

- 整改前基线 1,176 项（Unit 535、Integration 426、LLM-MCP 215；跳过 9）来自 Batch 1.3 前一次隔离副本完整运行日志，已原样归档。本批新增 6 个单元测试方法（`test_geometry_verify_batch1_3.py`）与 2 个集成测试方法（`test_geometry_verify_mcp_batch1_3.py`），完整回归变为单元 541（535+6）、集成 428（426+2）；新增测试已包含在完整回归内，**不重复累计**。
- 整改后完整回归共运行 1,184 项：通过 1,175、跳过 9（SciPy 4 + MuJoCo 5）、失败/错误 0，三个退出码均为 0。与基线相比只增加 8 项新测试，无新增失败或误拒修复导致的回归。
- 各批次新增测试 84 项（含 Batch 1.1 53 项、Batch 1.2 18 项、V1-V3 补充 5 项、Batch 1.3 8 项）在隔离可选环境全部实际执行通过（84/84）；这些用例已包含在完整回归中，不再次计入总数。
- 主环境完整回归中跳过的 9 项为可选 SciPy/MuJoCo 用例，未计入通过；可选专项 10 项实际执行通过。
- 未执行项：`tests/simulation` 无 `test_*.py`，不在本次三个完整回归命令内，未计入任何通过数。
- 反例/容差/兼容性原始日志均位于 `docs/integration_batches/batch1_3/logs/`，不含 API Key、密码或其他敏感信息。