# Batch 1.2 测试报告

## 环境

- Python 3.12.0，NumPy 2.2.4，Windows 11。
- 主环境无 SciPy、MuJoCo；`pyproject.toml` 未修改，无新增运行时依赖。
- 可选隔离环境复用临时目录 `rsl_b11_scipy`（SciPy 1.18.1）与 `rsl_b11_mujoco2`（MuJoCo 4.1.0 + mujoco-core 4.1.0），仅通过 `PYTHONPATH` 注入。
- 完整回归与新增测试在隔离副本 `C:/Users/lenovo/AppData/Local/Temp/rsl_b12_verify/robot_skill_library` 执行，不污染工作区与历史 `_runs` 记录。

## 实际命令

完整回归（隔离副本，主环境）：

```powershell
python -X utf8 -B -m unittest discover -s tests/unit -p "test_*.py" -t .
python -X utf8 -B -m unittest discover -s tests/integration -p "test_*.py" -t .
python -X utf8 -B -m unittest discover -s llm_mcp_experiments -p "test_*.py" -t .
```

Batch 1.1 新增测试（主环境重新执行）：

```powershell
python -X utf8 -B -m unittest tests.unit.test_pca_degeneracy tests.unit.test_segment_plane_duplicates tests.unit.test_scipy_backend tests.unit.test_robot_model_numeric tests.integration.test_perception_mcp_batch1_1 tests.integration.test_mjcf_mujoco_oracle
```

Batch 1.2 新增测试（主环境）：

```powershell
python -X utf8 -B -m unittest -v tests.unit.test_geometry_verify_consistency tests.integration.test_geometry_verify_mcp_batch1_2
```

隔离可选环境（Batch 1.1 + 1.2 新增测试及可选依赖对照）：

```powershell
$env:PYTHONPATH="C:/Users/lenovo/AppData/Local/Temp/rsl_b11_scipy;C:/Users/lenovo/AppData/Local/Temp/rsl_b11_mujoco2"
python -X utf8 -B -m unittest -v tests.unit.test_pca_degeneracy tests.unit.test_segment_plane_duplicates tests.unit.test_scipy_backend tests.unit.test_robot_model_numeric tests.integration.test_perception_mcp_batch1_1 tests.integration.test_mjcf_mujoco_oracle tests.unit.test_geometry_verify_consistency tests.integration.test_geometry_verify_mcp_batch1_2
python -X utf8 -B -m unittest -v tests.unit.test_scipy_backend tests.integration.test_mjcf_mujoco_oracle
```

以上命令均带 `PYTHONUTF8=1`、`PYTHONDONTWRITEBYTECODE=1`。

## 数量与结果

| 阶段 | 套件 | 发现/运行 | 通过 | 失败 | 错误 | 跳过 | 未执行 | 退出码 | 证据 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 整改前基线（Batch 1.1 末状态） | tests/unit | 516 | 512 | 0 | 0 | 4 | 0 | 0 | logs/pre_batch1_2_unit.txt |
| 整改前基线（Batch 1.1 末状态） | tests/integration | 422 | 417 | 0 | 0 | 5 | 0 | 0 | logs/pre_batch1_2_integration.txt |
| 整改前基线（Batch 1.1 末状态） | llm_mcp_experiments | 215 | 215 | 0 | 0 | 0 | 0 | 0 | logs/pre_batch1_2_llm_mcp.txt |
| 整改后完整回归（主环境，隔离副本） | tests/unit | 531 | 527 | 0 | 0 | 4 | 0 | 0 | logs/full_unit.txt |
| 整改后完整回归（主环境，隔离副本） | tests/integration | 425 | 420 | 0 | 0 | 5 | 0 | 0 | logs/full_integration.txt |
| 整改后完整回归（主环境，隔离副本） | llm_mcp_experiments | 215 | 215 | 0 | 0 | 0 | 0 | 0 | logs/full_llm_mcp.txt |
| Batch 1.1 新增测试（主环境） | 6 个文件 | 53 | 44 | 0 | 0 | 9 | 0 | 0 | logs/new_batch1_1_tests_plain.txt |
| Batch 1.2 新增测试（主环境） | 2 个文件 | 18 | 18 | 0 | 0 | 0 | 0 | 0 | logs/new_batch1_2_tests_plain.txt |
| Batch 1.1 + 1.2 新增测试（隔离可选环境） | 8 个文件 | 71 | 71 | 0 | 0 | 0 | 0 | 0 | logs/new_batch1_1_and_1_2_tests_optional.txt |
| 可选依赖专项（SciPy 5 + MuJoCo 5，隔离环境） | 2 个文件 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | logs/optional_scipy_mujoco_tests.txt |

说明：

- 整改前 1,153 项（单元 516、集成 422、LLM-MCP 215；跳过 9）全通过。本批新增 15 个单元测试方法（`test_geometry_verify_consistency.py`）与 3 个集成测试方法（`test_geometry_verify_mcp_batch1_2.py`），因此完整回归为单元 531（516+15）、集成 425（422+3）；新增测试已包含在完整回归内，**不重复累计**。
- 整改后完整回归共运行 1,171 项：通过 1,162、跳过 9（SciPy 4 + MuJoCo 5）、失败/错误 0，三个退出码均为 0。与整改前相比无新增失败或错误，只增加 18 项新测试。
- Batch 1.1 新增测试在主环境 53 项中 44 通过、9 跳过；在隔离可选环境 71 项合并运行中全部 71 项通过（含 Batch 1.1 53 项与 Batch 1.2 18 项），可选专项 10 项实际执行 SciPy/MuJoCo 对照全部通过。跳过项未计入通过；可选环境重复执行既有用例未再次计入完整回归总数。
- 未执行项：`tests/simulation` 无 `test_*.py`，不在本次要求的三个 discover 命令内，未计入通过。
- 整改前反例复现与整改后拦截证据：[logs/before_counterexamples.txt](logs/before_counterexamples.txt)、[logs/after_counterexamples.txt](logs/after_counterexamples.txt)。

## 原始日志清单

`docs/integration_batches/batch1_2/logs/`：`before_counterexamples.txt`、`after_counterexamples.txt`、`pre_batch1_2_unit.txt`、`pre_batch1_2_integration.txt`、`pre_batch1_2_llm_mcp.txt`、`full_unit.txt`、`full_integration.txt`、`full_llm_mcp.txt`、`new_batch1_1_tests_plain.txt`、`new_batch1_2_tests_plain.txt`、`new_batch1_1_and_1_2_tests_optional.txt`、`optional_scipy_mujoco_tests.txt`、`compatibility_check.txt`。日志不含 API Key、密码或其他敏感信息。