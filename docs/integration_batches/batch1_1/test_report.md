# Batch 1.1 测试报告

## 环境

- Python 3.12.0，NumPy 2.2.4，Windows 11（Git Bash / PowerShell 可用）。
- 主环境未安装 SciPy、MuJoCo；核心依赖仍只有 `numpy>=1.24`、`PyYAML>=6.0`（`pyproject.toml` 未修改）。
- 可选隔离环境：临时目录安装 `scipy==1.18.1`、`mujoco==4.1.0`（含 `mujoco-core==4.1.0`），通过 `PYTHONPATH` 使用，不写入工程或核心依赖。
- 最终完整回归和新增测试均在隔离副本 `C:/Users/lenovo/AppData/Local/Temp/rsl_b11_verify/robot_skill_library` 执行；工作区不产生测试运行文件。基线运行产生的 `llm_mcp_experiments/_runs/` 6 个历史文件已恢复为 HEAD 内容。

## 实际命令

基线（整改前，当前工作区）与最终完整回归使用同一 discover 参数；最终在隔离副本中执行：

```powershell
python -m unittest discover -s tests/unit -p "test_*.py" -t .
python -m unittest discover -s tests/integration -p "test_*.py" -t .
python -m unittest discover -s llm_mcp_experiments -p "test_*.py" -t .
```

最终命令加 `-X utf8 -B` 并设置 `PYTHONUTF8=1`、`PYTHONDONTWRITEBYTECODE=1`。新增测试单独执行：

```powershell
python -X utf8 -B -m unittest -v tests.unit.test_pca_degeneracy tests.unit.test_segment_plane_duplicates tests.unit.test_scipy_backend tests.unit.test_robot_model_numeric tests.integration.test_perception_mcp_batch1_1 tests.integration.test_mjcf_mujoco_oracle
```

可选依赖隔离环境执行同一命令，前缀：

```powershell
$env:PYTHONPATH="C:/Users/lenovo/AppData/Local/Temp/rsl_b11_scipy;C:/Users/lenovo/AppData/Local/Temp/rsl_b11_mujoco2"
```

数值取证脚本：

```powershell
python -X utf8 -B docs/integration_batches/batch1_1/validate_numeric.py
```

分别在不带/带可选 `PYTHONPATH` 的环境运行，输出 `logs/numerical_validation_plain.json` 与 `logs/numerical_validation_with_optional.json`。

## 数量与结果

| 阶段 | 套件 | 发现/运行 | 通过 | 失败 | 错误 | 跳过 | 未执行 | 退出码 | 证据 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 修改前 | tests/unit | 472 | 472 | 0 | 0 | 0 | 0 | 0 | logs/baseline_unit.txt |
| 修改前 | tests/integration | 413 | 413 | 0 | 0 | 0 | 0 | 0 | logs/baseline_integration.txt |
| 修改前 | llm_mcp_experiments | 215 | 215 | 0 | 0 | 0 | 0 | 0 | logs/baseline_llm_mcp.txt |
| 修改后（完整回归，主环境） | tests/unit | 516 | 512 | 0 | 0 | 4 | 0 | 0 | logs/final_unit.txt |
| 修改后（完整回归，主环境） | tests/integration | 422 | 417 | 0 | 0 | 5 | 0 | 0 | logs/final_integration.txt |
| 修改后（完整回归，主环境） | llm_mcp_experiments | 215 | 215 | 0 | 0 | 0 | 0 | 0 | logs/final_llm_mcp.txt |
| 新增测试（主环境单独执行） | 6 个新增测试文件 | 53 | 44 | 0 | 0 | 9 | 0 | 0 | logs/new_tests_plain_env.txt |
| 新增测试（隔离可选环境） | 6 个新增测试文件 | 53 | 53 | 0 | 0 | 0 | 0 | 0 | logs/new_tests_optional_env.txt |
| 数值验证脚本（主环境） | validate_numeric.py | — | 退出码 0 | — | — | — | 可选段标记 executed=false | 0 | logs/numerical_validation_plain.json |
| 数值验证脚本（隔离环境） | validate_numeric.py | — | 退出码 0 | — | — | — | 无 | 0 | logs/numerical_validation_with_optional.json |

说明：

- 修改前 1,100 项全通过。新增 44 个单元测试方法（17 PCA + 11 RANSAC + 5 SciPy + 11 模型数值）与 9 个集成测试方法（4 MCP + 5 MuJoCo），因此完整回归变为单元 516（472+44）、集成 422（413+9）；新增测试已包含在完整回归中，**不重复相加**。
- 主环境完整回归共运行 1,153 项：通过 1,144，跳过 9（SciPy 4 项 + MuJoCo 5 项），失败/错误 0。9 项跳过在隔离可选环境中全部实际执行通过（新增 53 项全部 53 通过）；跳过未计入通过数，也不把可选环境再次运行的 53 项计入完整回归总数。
- 可选环境中的 `test_scipy_backend` 实际走 cKDTree 数值路径；`test_mjcf_mujoco_oracle` 实际导入 MuJoCo 4.1.0 对照。主环境未安装时显示显式 skip 原因，无伪成功。
- 未执行项：`tests/simulation` 无 `test_*.py`，不在本次要求的三个 discover 命令内，未计入任何通过数；MuJoCo 仅用于隔离测试，未接入 Library 运行时。
- 原始日志均位于 `docs/integration_batches/batch1_1/logs/`，不含 API Key、密码或其他敏感信息。

## 关键日志

- 基线：`baseline_unit.txt`（Ran 472 OK）、`baseline_integration.txt`（Ran 413 OK）、`baseline_llm_mcp.txt`（Ran 215 OK）。
- 最终：`final_unit.txt`（Ran 516 OK skipped=4）、`final_integration.txt`（Ran 422 OK skipped=5）、`final_llm_mcp.txt`（Ran 215 OK）。
- 新增/隔离：`new_tests_plain_env.txt`、`new_tests_optional_env.txt`、`numerical_validation_plain.json`、`numerical_validation_with_optional.json`、`before_after_pca_ransac.txt`、`compatibility_check.txt`。