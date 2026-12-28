# examples — 可运行示例

状态：**已实现**。示例均从项目根目录以模块方式运行：

```bash
python3 -m examples.registry_example
python3 -m examples.mock_adapter_example
python3 -m examples.fk_ik_example
python3 -m examples.pick_and_place_example
python3 -m examples.mujoco_simulation_example --output docs/mujoco_simulation_results.json
python3 -m examples.mujoco_camera_example   # 相机截图；--viewer 打开交互窗口
```

| 文件 | 内容 |
|---|---|
| `_setup.py` | 构建 `SkillRegistry` + `SkillExecutor` 上下文；默认 Mock，可传入 MuJoCo 等适配器；`ALL_CLASSES` 是 78 个技能的完整注册清单 |
| `registry_example.py` | 注册、检索、describe 与依赖检查 |
| `mock_adapter_example.py` | Mock 关节/笛卡尔运动、夹爪与轨迹 |
| `fk_ik_example.py` | 平面 FK/IK 与 FK 回代验证 |
| `pick_and_place_example.py` | 复合技能调用与步骤记录 |
| `mujoco_simulation_example.py` | MuJoCo 仿真实验：FK 一致性、运动精度、Pick-and-Place、失败路径与能力边界（`source=simulation`） |
| `mujoco_camera_example.py` | MuJoCo 相机：overview/top/wrist 离屏截图保存，`--viewer` 打开交互式窗口 |

除 `mujoco_simulation_example.py` 外，其余示例与默认测试使用 `source=mock`。
MuJoCo 示例为平面臂简化仿真（weld 抓取、无垂直升降/接触摩擦），详见
[`docs/MuJoCo仿真验证报告.md`](../docs/MuJoCo仿真验证报告.md)，不代表真实机器人验证。

## 实验版本历史

实验版本代表**一批实验**，不是软件版本。原始记录保留在原目录，本表只建索引。
版本规范见 [`experiments/README.md`](experiments/README.md)，机器可读清单见
[`experiments/manifest.json`](experiments/manifest.json)。

| 版本 | 实验时间 | 实验目的 | 实验内容 | 实验结论 |
|---|---|---|---|---|
| [v1.0](experiments/v1.0/README.md) | 2026-12-04 | LLM 与 MCP 基础能力 | 技能发现、单技能调用、多技能组合、能力边界、代码生成（A/B） | **已验证**（真实 LLM + MCP；含 4 条 APIConnectionError 记录） |
| [v1.1](experiments/v1.1/README.md) | 2026-12-05 | MCP 接口与性能优化 | 批量/compact/检索接口的真实 MCP 基准 | **已验证**（32→1 次调用；compact/full Token 比 26.98%） |
| [v1.2](experiments/v1.2/README.md) | 2026-12-09 | LLM 任务级 Agent 集成 | 空间计算、抓取放置、仅规划、三类失败恢复、不支持能力 | **已验证**（offline/Mock；无仿真/硬件） |
| [v1.3](experiments/v1.3/README.md) | 2026-12-10（历史 32 次 + E07 run03 + 最终复核 run04 = 34 次） | LLM-MCP 独立实验体系与最终验收 | 10 个关键测试模块；最终复核仅执行 E07 run04 | **通过验收**（run04 Oracle passed；R-01、Oracle 一致性、Token 上下文压缩和 Manifest 均复验通过；见 `docs/LLM_MCP_v1.3最终验收复核报告.md`） |

### 原始数据、代码与报告索引

路径均相对项目根目录（`robot_skill_library/`）。

| 版本 | 原始实验数据 | 实验代码 | 正式报告 |
|---|---|---|---|
| v1.0 | `../../lib-Report/experiments/`、`experiments_round2/`、`experiments_round2_attempts/` | `llm_mcp_experiments/run_experiments.py`、`tasks.py`、`evaluate.py` | `../../lib-Report/results/summary.md`、`conclusions.md` |
| v1.1 | `docs/benchmark_common_skills.json` | `llm_mcp_experiments/benchmark_common_skills.py` | `docs/Common算法与MCP接口优化报告.md` |
| v1.2 | `llm_mcp_experiments/_runs/task_agent/` | `llm_mcp_experiments/task_agent.py`、`task_policy.py`、`run_task_scenarios.py` | `docs/LLM任务级集成报告.md` |
| v1.3 | `llm_mcp_experiments/_runs/v1.3/`（E01–E09 实验子目录 + 34 次记录 + `test_reports/`） | `llm_mcp_experiments/v13/`、`task_agent.py`、`task_policy.py`、`run_task_scenarios.py` | `docs/LLM_MCP_v1.3最终验收复核报告.md`（最新）、`docs/LLM_MCP_v1.3最终验收报告.md`（保留）、`docs/LLM_MCP_v1.3修复后独立复验报告.md`、`docs/LLM_MCP_v1.3独立实验报告.md`、`examples/experiments/v1.3/README.md` |

> 历史失败记录未覆盖；本轮 4 条目标记录已无损归档到规定子目录。失败记录（2026-12-04 的 4 条
> `APIConnectionError`、2026-12-09 的早期 `pick_place` failed）均保留。
> 3D 运动学、执行层安全整改与自动化测试报告属于代码验证/审计，不是
> LLM-MCP 实验，不归入 v1.x 实验版本。

