# v1.0 — LLM 与 MCP 基础能力实验

- **版本**：v1.0
- **版本状态**：completed
- **实验日期**：2026-12-04（UTC `recorded_at` 08:19:05–11:00:17；本地日期同为 2026-12-04）
- **实验目的**：验证真实 LLM 能否在技能库契约约束下完成技能发现、Metadata 读取、
  单技能调用、多技能组合、能力边界识别与生成代码复用。
- **实验环境**：真实 DeepSeek `deepseek-flash` + 官方 MCP Client（stdio）；
  MCP Server 为 offline 计算模式；仅使用 Common L1 技能；不接入仿真或硬件。
- **实验代码**：`llm_mcp_experiments/run_experiments.py`、`tasks.py`、`evaluate.py`、
  `generate_report.py`、`mcp_bridge.py`、`skill_client.py`、`code_runner.py`。
- **原始数据**：项目外 `../../lib-Report/`（相对项目根目录），原始文件未移动：
  - `../../lib-Report/experiments/`：round1 共 87 条；
  - `../../lib-Report/experiments_round2/`：round2 补跑 10 条；
  - `../../lib-Report/experiments_round2_attempts/`：失败重试 4 条。
- **实验报告**：`../../lib-Report/README.md`、`../../lib-Report/results/summary.md`、
  `../../lib-Report/results/conclusions.md`。

## 实验清单

| 编号 | 实验 | 任务/组别 | 原始记录 | 结论 |
|---|---|---|---|---|
| E01 | 技能自主发现 | 5 任务 × B × 3 次；round2 补 1 条 | `../../lib-Report/experiments/exp1_discovery`、`experiments_round2/exp1_discovery` | 已验证 |
| E02 | 单技能调用 | 5 任务 × A/B × 3 次 | `../../lib-Report/experiments/exp2_single_skill` | 已验证 |
| E03 | 多技能组合 | 3 任务 × A/B × 3 次 | `../../lib-Report/experiments/exp3_composition` | 已验证 |
| E04 | 能力边界识别 | 2 任务 × B × 3 次 | `../../lib-Report/experiments/exp4_scope` | 已验证 |
| E05 | 代码生成与复用 | 3 任务 × A/B × 3 次；round2 补 9 条 | `../../lib-Report/experiments/exp5_codegen`、`experiments_round2/exp5_codegen`、`experiments_round2_attempts/exp5_codegen` | 已验证 |

## 结论

- **E01 已验证**：技能发现与 Metadata 读取准确率 100%。1 条
  `APIConnectionError` 失败记录保留，未覆盖。
- **E02 已验证**：正常、边界与非法输入均有原始记录；预期拒绝不混入错误率。
- **E03 已验证**：多技能组合与 handoff 由原始记录独立复算。
- **E04 已验证**：超范围任务被正确识别并拒绝执行。
- **E05 已验证**：A/B 对照、代码层 MCP 调用与独立数值核对有原始记录；
  `experiments_round2_attempts/` 中 4 条失败/重试记录保留（3 条
  `APIConnectionError`，1 条其他结果）。
- 本版本所有结果均为 **Mock/offline 计算**，不是物理仿真或真实硬件验证。

## 尚未解决的问题

- 历史记录中部分 request 级 Token 明细缺失，已标记“未记录”，未填 0。
- 早期 `APIConnectionError` 记录无法补出完整对话，只能保留原始失败状态。
- round2 与 attempts 目录属于补跑/重试，不是新的实验版本；统计时按
  `(task_id, group, run)` 合并，原始文件全部保留。
- 本版本未覆盖任务级 Agent、多轮恢复、Mock 动作执行与安全白名单。

## 索引与命名

- 历史文件保留原名；规范名称映射见 [`../manifest.json`](../manifest.json)
  中的 `canonical_name`（如 `v1.0_20261204_E01_skill_discovery_runNN`）。
- 版本管理规则见 [`../README.md`](../README.md)。
