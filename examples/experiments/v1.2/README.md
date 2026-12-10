# v1.2 — LLM 任务级 Agent 集成实验

- **版本**：v1.2
- **版本状态**：completed
- **实验日期**：2026-12-09（原始任务记录文件名时间戳 16:51:32–17:00:48，本地时间）
- **实验目的**：验证 LLM 能否通过 MCP 完成任务级技能发现、Metadata 使用、
  多技能编排、规划/执行区分、失败诊断与有限恢复，以及不支持能力的识别。
- **实验环境**：真实 DeepSeek `deepseek-flash` + 官方 MCP Client（stdio）。
  - 空间计算与不支持能力场景：MCP Server **offline**（无 RobotAdapter）。
  - 抓取放置、仅规划、失败恢复场景：MCP Server 显式 `--mode mock`，
    注入独立 `MockRobotAdapter` 与固定桌面场景。
  - 全部结果为 **offline 计算或 Mock**，没有 MuJoCo 仿真或真实硬件验证。
- **实验代码**：
  - `llm_mcp_experiments/task_agent.py`（TaskAgent / TaskRecord / provenance 校验）
  - `llm_mcp_experiments/task_policy.py`（白名单、调用顺序、恢复上限）
  - `llm_mcp_experiments/task_scenarios.py`（场景定义）
  - `llm_mcp_experiments/run_task_scenarios.py`（运行器）
  - `robot_skill_mcp/backends.py`、`robot_skill_mcp/__main__.py`（显式 mock 模式）
  - `llm_mcp_experiments/live_task_check.py`（真实 LLM 验收测试）
- **原始数据**：`llm_mcp_experiments/_runs/task_agent/`（项目根目录相对路径）。
- **实验报告**：`docs/LLM任务级集成报告.md`。

> 本文件中的路径均相对项目根目录（`robot_skill_library/`）；Markdown 链接除外。

## 实验清单

| 编号 | 场景 | 模式 | 最终状态 | 原始记录 | 结论 |
|---|---|---|---|---|---|
| E01 | 任务级空间计算 | offline | planned | `llm_mcp_experiments/_runs/task_agent/spatial_20261209_165132.json` | 已验证 |
| E02 | 抓取放置编排 | mock | success | `llm_mcp_experiments/_runs/task_agent/pick_place_20261209_165310.json`（早期 failed，保留）、`llm_mcp_experiments/_runs/task_agent/pick_place_20261209_165550.json`（success） | 已验证 |
| E03 | 仅规划（不执行） | mock | planned | `llm_mcp_experiments/_runs/task_agent/pick_place_plan_only_20261209_165948.json` | 已验证 |
| E04 | 目标不可达恢复 | mock | failed | `llm_mcp_experiments/_runs/task_agent/recovery_unreachable_20261209_165724.json` | 已验证 |
| E05 | 缺失物体诊断 | mock | failed | `llm_mcp_experiments/_runs/task_agent/recovery_missing_object_20261209_165836.json` | 已验证 |
| E06 | 抓取验证失败恢复 | mock | failed | `llm_mcp_experiments/_runs/task_agent/recovery_grasp_failure_20261209_165905.json` | 已验证 |
| E07 | 不支持能力识别 | offline | unsupported | `llm_mcp_experiments/_runs/task_agent/unsupported_two_hand_20261209_170048.json` | 已验证 |

## 结论

- **E01 已验证**：组合 7 个技能，得到目标位姿 `[0.4, 0.15, 0.02] m` 并独立验证；
  `planned` 表示规划/计算完成，不是机器人动作。
- **E02 已验证**：组合 17 个技能完成抓取放置，最终 `success`；provenance 为
  `execution_source=mock`、`validation_environment=mock_scene`。早期一次 failed run
  因恢复预算判定过严，修复后重跑成功；失败记录保留。
- **E03 已验证**：11 步规划链路，未执行机器人动作，报告 `planned`。
- **E04 已验证**：可达性检查判定不可达，恢复 1 次后 `failed`，未谎报成功。
- **E05 已验证**：缺失物体错误含 `object_id` 细节，诊断后 `failed`。
- **E06 已验证**：抓取验证失败，恢复 2 次后达到预算，`failed`。
- **E07 已验证**：只读抓取策略 Metadata，未执行技能，报告 `unsupported`。
- **补充**：`live_task_check.py` 的 2 项真实 LLM 验收（空间计算、unsupported）
  通过；该测试不单独保存结果文件，故不进入 manifest 的 `raw_records`。
- 所有结论均为 **offline / Mock**，不是仿真或硬件验证。

## 尚未解决的问题

- 真实 LLM 输出具有随机性，表中是单次运行记录，不是稳定成功率。
- Mock 是内存状态模拟，不做重力、碰撞、摩擦或物理稳定性。
- 白名单为静态清单，新技能需人工审查后加入。
- 失败恢复只验证有限重试/停止，不验证复杂 replan 或人工接管。
- 未接入 MuJoCo 或真实机器人；`RobotAdapter` 的仿真/接触/场景查询缺口见报告。
- 早期 `pick_place_20261209_165310.json` 为失败记录，保留不覆盖。

## 索引与命名

- 规范名称见 [`../manifest.json`](../manifest.json)，例如
  `v1.2_20261209_E01_spatial_task_run01`。
- 原始文件保留原名；版本管理规则见 [`../README.md`](../README.md)。
