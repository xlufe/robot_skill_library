# tests — 测试

分三层：单元测试（`tests/unit`）、集成测试（`tests/integration`）与 LLM-MCP 实验模块的离线测试（`llm_mcp_experiments/test_*.py`），由 `run_tests.py` 统一执行并生成 `docs/测试报告.md`。

执行层安全专项测试见 `tests/integration/test_execution_safety.py`：MoveToJoints 限位/名称/新鲜度/到位验证、ExecuteTrajectory 执行前后校验、抓取策略与坐标系、笛卡尔轨迹约束拒绝。

报告中的分类状态、发现/执行/通过/失败/错误/跳过/预期失败/意外成功数量均来自本次真实 `unittest.TestResult`，不做硬编码。失败/错误等按 `TestCase` 去重：同一测试方法内多个 `subTest` 失败只计一个失败用例，但每条子测试的原始堆栈仍完整保留；`unittest` 原始汇总行可能按子测试事件显示 `failures=N`，两种口径不同。存在失败、错误或 `unexpectedSuccess` 时脚本退出码非零；报告生成器自身的测试见 `tests/unit/test_run_tests_report.py`。

测试运行器**优先使用宿主已安装的 PyYAML**；只有确认无法导入时才把
`llm_mcp_experiments/_yaml_shim` 注入 `sys.path` 与子进程 `PYTHONPATH`，并在报告
“验证声明”中记录本次采用的来源。`test_run_tests_report.py` 分别覆盖真实 `yaml`
包优先与缺失时回退 shim 两条路径；子进程测试验证 MCP stdio 测试所需的导入环境。
完整测试依赖 `pip install -e ".[test]"`（含 `mcp` 与 `openai`）。

须清晰区分已实现、已验证、待实现及研究设想；仿真/Mock 结果不得标记为真实机器人验证。

## 仿真测试（tests/simulation）

MuJoCo 仿真测试需要可选依赖 `mujoco`；未安装时测试自动 skip：

```powershell
python -m unittest tests.simulation.test_mujoco_adapter -v
```

当前为平面臂简化仿真（weld 抓取、无垂直升降/接触摩擦/相机），结果与边界见
[`docs/MuJoCo仿真验证报告.md`](../docs/MuJoCo仿真验证报告.md)。该分类已纳入
`tests/run_tests.py` 的分类测试报告（缺少 `mujoco` 时整组自动 skip）。

第一批模型导入、几何计算和真实 MCP stdio 测试在隔离副本运行，命令和数量见[测试报告](../docs/integration_batches/batch1/test_report.md)。
