# LLM-MCP v1.3 整改实施记录

> 本文件只记录**代码整改、测试结果与整改状态**，不是实验执行报告。
> v1.3 正式实验结果与独立结论见 `docs/LLM_MCP_v1.3独立实验报告.md`。
> 本轮**未执行任何正式实验**，未向 `llm_mcp_experiments/_runs/v1.3/` 写入或覆盖任何记录；
> 首轮 17 次真实运行原始数据保持只读。

- 整改日期：2026-12-10
- 整改触发：独立执行者报告中的 D-01（Oracle 证据传递缺陷）、D-02（token 预算偏紧）、
  D-03（多轮调用成本偏高）
- 整改性质：修复实验代码与记录完整性，并补充测试与档案；不改变技能算法、RobotModel、
  RobotAdapter、MCP 工具签名、Skill ID 与硬件逻辑

## 1. 整改范围与约束

- 只修改现有源码：`llm_mcp_experiments/verifier.py`、`v13/runner.py`、`v13/experiments.py`、
  `v13/metrics.py`、`llm_mcp_experiments/llm_agent.py`、`llm_mcp_experiments/mcp_bridge.py`
- 测试：修改 `test_v13_oracle.py`、`test_v13_runner_deterministic.py`；新增
  `test_v13_budget.py`、`test_v13_manifest.py`
- Schema：`examples/experiments/manifest.schema.json`（唯一 manifest Schema 位置）
- 档案：`examples/README.md`、`examples/experiments/README.md`、
  `examples/experiments/manifest.json`、`examples/experiments/v1.3/README.md`
- 临时脚本统一放在 `llm_mcp_experiments/_tmp/v1.3/`，整改完成后清理
- 不新增项目根目录报告文件；不新建重复目录；不复制已有源码或 README

## 2. D-01 修复：Oracle 读不到执行输出

**根因**：真实 LLM 路径的 `TaskRecord.execution_steps` 只有执行骨架
（`skill_id/status/run_id/context_id/inputs` 等），数值 `outputs` 保存在
`TaskRecord.step_results`；而 `runner._build_record()` 把骨架直接写入记录顶层
`executions`，`verifier._executions()` 又优先返回非空顶层列表，导致 Oracle 与 metrics
读到的 `outputs` 恒为空：E01/E02 判 `inconclusive`、E06 数值检查判 `failed`。

**修复**：

1. `verifier.py` 新增公开函数 `merge_executions(evidence)`：以顶层 `executions` 或
   `record.execution_steps` 为骨架，按 `index`（缺失时按 `skill_id` 顺序）合并
   `record.step_results` 的 `outputs/status/error`，不覆盖骨架已有证据；无骨架时直接
   返回 `step_results`。`_executions()` 改为调用该函数。
2. `runner.py` 新增 `_merged_executions(record_dict)`；`_build_record()` 在写记录前
   把合并结果回写 `record.execution_steps`，并统一用于 `evidence["executions"]`、
   记录的顶层 `executions` 与 `agent.execution_steps`，保证 Oracle、metrics、记录三者
   看到同一份证据。
3. `metrics.py` 的 `_executions()` 复用 `verifier.merge_executions`，避免 Oracle 与
   指标使用不同证据。

**E02 兼容修复**：首轮实际调用 `transform_points` 时输入为单点
`points=[0.6,0.8,0.0]`（技能返回 1D `transformed=[0.7,1.0,0.3]`），而 Oracle 以批量形状
比较，导致 `handoff` 与 `transform_numeric` 判失败。`verifier.py` 的
`check_transform_points()` 与 `oracle_e02` 改为按实际输入形状复算（单点/批量均支持）。

**影响面**：历史 17 份记录未改动；新 run 的顶层 `executions` 将携带 `outputs`。
离线复算结果见第 7 节。

## 3. D-02/D-03 整改：预算与成本控制

**预算调整**（依据首轮实际消耗最大值加波动余量，仍保留硬上限）：

| 实验 | 首轮实际最大 token | 原预算 | 新预算 |
|---|---|---|---|
| E01 | 45019 | 50000 | 80000 |
| E06 | 140286 | 60000 | 180000 |
| E07 | 169708 | 80000 | 200000 |
| E09 | 41259 | 40000 | 80000 |

E02（实际 29848/60000）、E03（239/20000）保持原预算；确定性实验 E04/E05/E08 预算仍为
`max_turns=0, token_budget=0`，不产生 token/轮次检查。预算定义与依据注释在
`llm_mcp_experiments/v13/experiments.py::_budget`。

**超预算提前终止（D-03）**：`LlmAgent.run()` 新增 `token_budget` 参数（未显式传入时读取
环境变量 `RSL_EXPERIMENT_TOKEN_BUDGET`），累计 token 达到预算即停止工具循环，记录
`stop_reason="token_budget_reached"`；正常结束为 `"final"`，达到轮数上限为
`"max_turns_reached"`，LLM 异常为 `"llm_error"`。runner 在 live_task/no_tools 执行前
注入预算、执行后清理环境变量。该机制避免单次实验无界消耗，同时预算超限仍由 Oracle
`token_budget` 检查判 `failed`。

## 4. 记录可复核性增强

首轮记录中 Oracle 依赖的部分证据未落盘，导致独立复核需要人工从 `tool_calls` 反推。
本次整改在记录中补充：

- 顶层 `budget`、`budget_usage`（turns/total_tokens/latency_s）、`stop_reason`；
- 顶层 `traces`（真实 `get_execution_trace` 结果；确定性 runner 也收集并保存）；
- 顶层 `evidence`：`policy_probes`（E04）、`contexts` 与隔离标志（E05）、
  `unrelated_success_does_not_clear_failure`/`post_recovery_oracle_validation`/
  `false_success`/`recovery_accuracy` 等恢复标志（E08）；
- `record.token_usage` 回填（此前只在 `metrics.token_usage` 中可见，Oracle 的 token
  检查无法从记录主体复核）；
- `metrics.py` 新增 `budget`/`budget_usage`/`budget_checks`/`budget_exceeded`/
  `stop_reason` 指标，缺失证据返回 `null` 而不是伪造 0；
- `mcp_bridge.py` 在 `call()` 中记录 `call_records`（名称/参数/结果/错误/耗时），供审计与
  断连诊断使用；不改变工具签名与返回语义。

## 5. manifest 与 Schema

- 新增 `examples/experiments/manifest.schema.json`，作为 manifest 的**唯一** JSON Schema；
  `llm_mcp_experiments/` 下不再出现 `manifest*.schema.json`（由测试保证）。
- `examples/experiments/manifest.json` 的 v1.3 条目最终登记磁盘实际 **32 次**真实运行
  （`runs` 数组：首轮 17 + 复验 15；每条含 phase/status/acceptance_status 与
  json/jsonl/log/environment/oracle 相对路径），保留独立执行者写入的
  `conclusion`/`raw_records`/`report` 字段，并保留 `remediation`/
  `remediation_report`。复验完成后版本状态为 `completed`、阶段验收为 `accepted`。
- 状态枚举扩展：版本状态增加 `completed_with_reservations`，单次实验状态增加 `executed`；
  `examples/experiments/README.md` 同步说明。

## 6. 测试

新增/修改测试（全部确定性，不调用真实 LLM API）：

| 测试文件 | 内容 | 数量 |
|---|---|---|
| `test_v13_oracle.py` | 新增 D-01 回归（骨架无 outputs + step_results 合并）、E02 单点输入、E06 缺证据 `inconclusive` | 16 |
| `test_v13_runner_deterministic.py` | 新增 budget/stop_reason 记录、顶层 executions 与 step_results 一致、决策证据与 traces 落盘 | 9 |
| `test_v13_budget.py` | 预算定义、D-02 下限防回退、token/time/turns 超限判定、metrics 预算指标、LlmAgent 预算终止（mock client） | 12 |
| `test_v13_manifest.py` | manifest Schema 校验、Schema 唯一性、runs 与磁盘记录双向一致、命名规范、run 状态一致、无密钥 | 11 |

v1.3 专项测试合计 **81 项**（含 `test_v13_mcp_integration.py` 3 项真实 MCP stdio 用例）。
全量回归：**986 个测试全部通过**（发现 986，通过 986，失败 0，错误 0，跳过 0），
测试报告见 `docs/测试报告.md`。

## 7. 离线复算验证（只读，不是重跑）

以首轮 17 份原始记录为输入（只读），重建 evidence（合并 step_results、从 tool_calls
恢复 `get_execution_trace`、使用首轮预算），重新调用 `evaluate_oracle` 与
`_finalize_with_budgets`，用于验证 D-01 修复的判定变化：

| 实验 | 记录数 | 首轮判定 | 修复后复算（首轮预算） | 修复后复算（调整后预算） |
|---|---|---|---|---|
| E01 | 3 | inconclusive×3 | passed×3 | passed×3 |
| E02 | 3 | inconclusive×3 | passed×3 | passed×3 |
| E03 | 2 | passed×2 | passed×2 | passed×2 |
| E06 | 3 | failed×3 | passed×2、failed×1（token） | passed×3 |
| E07 | 1 | failed | failed（token 169708>80000） | passed |
| E09 | 2 | failed×1、passed×1 | failed×1（token）、passed×1 | passed×2 |
| E04/E05/E08 | 3 | passed | 未复算 | 未复算 |

说明：

- E04/E05/E08 首轮记录未保存 `policy_probes`/隔离标志/恢复标志等决策证据，无法仅凭
  原始 JSON 复算 Oracle；本次整改已将这些证据写入记录，重跑后可离线复核。
- 表中“修复后复算”是**代码层回归验证**，不是正式实验结论；v1.3 的正式判定仍以真实
  重跑的新 run 为准。
- 原始 17 份记录未修改、未覆盖；复算脚本只在 `llm_mcp_experiments/_tmp/v1.3/` 临时存在，
  已清理。

## 8. 未重跑声明与遗留问题

- 本轮**未执行** E01–E09 任何正式 run，未新增 run 编号，未修改 `_runs/v1.3/`。
- 待复核：E01/E02/E06（D-01 修复后）、E07/E09（D-02 预算调整后）、E06 run3（预算）；
  需设置 `RSL_LIVE_LLM=1` 后重跑，新 run 自动递增，不覆盖历史记录。
- E04/E05/E08 首轮判定已通过；其决策证据落盘增强后，重跑可完整复算。
- 已知缺陷 `perception.estimate_object_dimensions`（`'dict' object has no attribute
  'dimensions'`）未修复、未绕过，仍登记为 `PERCEPTION_DIMENSIONS_DICT_ATTRIBUTE`。
- MuJoCo 仿真与真实硬件仍不在本版本范围。

## 9. 文件清单

**修改（现有文件）**

| 文件 | 修改内容 |
|---|---|
| `llm_mcp_experiments/verifier.py` | `merge_executions`（D-01）、`_outputs` 嵌套回退、E02 单点兼容、E06 缺证据 `inconclusive` |
| `llm_mcp_experiments/v13/runner.py` | `_merged_executions` 写回、budget/usage/stop_reason/traces/evidence 记录、trace 兜底收集、预算注入、日志行 |
| `llm_mcp_experiments/v13/experiments.py` | D-02 预算调整与依据注释 |
| `llm_mcp_experiments/v13/metrics.py` | 复用 `merge_executions`；`budget`/`budget_usage`/`budget_checks`/`budget_exceeded`/`stop_reason` |
| `llm_mcp_experiments/llm_agent.py` | `token_budget`、`stop_reason`、超预算提前终止、环境变量默认预算 |
| `llm_mcp_experiments/mcp_bridge.py` | `call_records` 调用记录（保留 `server_args` mock 模式支持） |
| `llm_mcp_experiments/test_v13_oracle.py` | D-01/E02/E06 回归测试 |
| `llm_mcp_experiments/test_v13_runner_deterministic.py` | 预算、证据、traces、executions 一致性断言 |
| `examples/README.md` | v1.3 执行结果与报告索引 |
| `examples/experiments/README.md` | 状态枚举（`completed_with_reservations`/`executed`）、目录结构、归档结论 |
| `examples/experiments/manifest.json` | v1.3 runs 登记（最终 32 次）、整改字段与报告路径 |
| `examples/experiments/v1.3/README.md` | 整改状态、测试清单、整改复核方式（第 15 节） |

**新增**

| 文件 | 内容 |
|---|---|
| `examples/experiments/manifest.schema.json` | manifest 的 JSON Schema（唯一位置） |
| `llm_mcp_experiments/test_v13_budget.py` | 预算定义/超限/metrics/LlmAgent 终止测试（12 项） |
| `llm_mcp_experiments/test_v13_manifest.py` | manifest Schema 与全量记录一致性测试（最终 10 项） |
| `docs/LLM_MCP_v1.3整改实施记录.md` | 本文件 |

## 10. 后续完善：D-01/D-02 边界与档案同步（2026-12-10）

独立执行者已完成 15 次修复后复验，磁盘现有 v1.3 运行 **32 次**（首轮 17 + 复验 15）。
本节只记录代码/档案层的后续完善，**未执行任何正式实验**，未新增 run，未修改历史
Oracle 结果或原始记录。

### 10.1 D-01 证据合并增强

- `merge_executions_with_report()`：优先唯一 `index`；重复 `index` 直接记冲突；
- 校验 `skill_id`、`run_id`、`context_id`，任一不一致即冲突，不静默选择；
- 多来源 `outputs/status/error` 必须一致，冲突保留骨架原值并返回 `inconclusive`；
- `execute_skill` 的原始 `tool_result` 纳入证据；未进入执行的拒绝调用不误报缺失；
- 缺少 `outputs`/`run_id`/`context_id` 等关键证据记 `missing`，Oracle 不得判 passed；
- `evaluate_oracle()` 统一追加 `evidence_merge` 检查；metrics 复用同一合并函数；
- runner 的 `_merged_executions` 改为复用 verifier 实现，记录与 Oracle 看到同一证据。

回归测试：`test_v13_oracle.py` 新增重复 index、skill/run/context 不一致、输出冲突、
tool_result 补证/冲突、缺 run/context 等 8 项。

### 10.2 D-02 预算前置约束

- LLM 请求前计算剩余预算；不足则不发请求，直接 `token_budget_reached`；
- 本次请求 `max_tokens=min(MAX_TOKENS, remaining)` 并写入 request 记录；
- 响应后若已达预算，**在工具调用之前**终止，禁止终止后继续执行工具；
- runner 通过参数传递预算，不再写全局 `RSL_EXPERIMENT_TOKEN_BUDGET`，避免并发污染；
- 环境变量仅作为未显式传参时的兼容默认；显式参数优先且不修改环境。

回归测试：`test_v13_budget.py` 新增 max_tokens 限流、预算耗尽不执行工具、0 预算
不请求、显式预算不污染环境、并发预算隔离等 7 项。

### 10.3 档案与测试

- `manifest.json` v1.3 `runs` 统一登记磁盘全部 **32** 条记录（首轮 17 + 复验 15），
  每条含 `phase/status/acceptance_status/json/jsonl/log/environment/oracle`；
- 版本/实验/单 run/阶段验收状态分别使用 `version_status`、`experiment.status`、
  `run.status`、`acceptance_status`；
- `manifest.schema.json` 增加上述字段约束；
- v1.3 专项测试 **65 项**通过（oracle 25 + budget 19 + manifest 12 + deterministic 9）；
- 全量测试 **1003 项**通过，0 失败/错误/跳过；
- 测试日志：`llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_test_execution_d01_d02.log`
  与 `v1.3_20261210_test_summary_d01_d02.json`；
- 未执行 E01–E09 任何正式 run；正式实验由独立执行者完成，本轮只检查配置与入口。

## 11. v1.3 最终修复：R-01 Provenance 与总 Token 预算

### 11.1 基线限制

- 任务指定基线为 `robot_skill_library(8).zip`，SHA-256
  `93e603c4fb83497bee106494d6c5def5d77b9071ed03b1c9f6f1ebe284355245`。
- 当前项目根目录及 `D:\桌面\mind_workroom` 下均未找到该 ZIP，因此本轮无法重新计算并核验
  ZIP 校验和；本轮基于当前工作区的 Agent A 整改版本继续实施。
- 本轮未执行新的正式 LLM 实验，未修改已有 32 次实验的 JSON、JSONL、LOG 或历史日期，
  未执行 Git commit。

### 11.2 R-01 根因与修复

**根因**

`core.skill_result.Provenance.computation()` 返回：

```text
execution_source=computation
validation_environment=computation
```

而 `llm_mcp_experiments/v13/provenance.py` 的统一枚举规定：

```text
computation -> offline
mock -> mock_scene | task_state_simulation
simulation -> simulation
hardware -> hardware
```

**修复**

- `Provenance.computation()` 的 `validation_environment` 改为 `offline`。
- 保留 `execution_source=computation`。
- 保留 `execution_mode=computation`。
- 新增可选参数分别保留 `observation_source`、`adapter_type`、`adapter_source`。
  “计算 + Mock 观测”可同时记录为 computation 执行和 mock 观测，不会提升为 Mock 执行，
  也不会把 Mock 观测伪装成真实传感器。
- `SkillResult.to_dict()` 继续序列化完整 Provenance，不丢失执行、观测和适配器来源。

### 11.3 Oracle 与记录级 Provenance 统一

- `provenance.py` 显式集中定义：
  - `MANAGED_ACTION_PREFIXES = ("execution.", "workflow.")`
  - `MANAGED_MOCK_STATE_SKILLS`，包括 `perception.get_scene_state`、
    `perception.estimate_object_pose`、`perception.estimate_object_dimensions`、
    `perception.estimate_robot_state` 和各类 `feedback.verify_*` /
    `feedback.detect_object_slippage`。
- `validate_action_steps()` 使用上述统一集合，继续检查 run/context 引用和环境映射。
- `oracle_e07()` 不再自行只遍历动作前缀，而是直接对合并后的执行步骤调用
  `validate_action_steps()`；E07 Oracle 的 `provenance_valid` 与
  `validate_record()` 使用同一规则。
- 对历史 E07 run02 做只读复核后，记录级校验与新 Oracle 都返回同一条历史问题：
  `perception.get_scene_state: validation_environment='computation' does not match execution_source='computation'`。
  历史 JSON 未被改写，保留问题作为原始证据。本修复使后续 `Provenance.computation()`
  产生的记录为 `offline`，不会继续生成该问题。

### 11.4 D-02 总 Token 预算实现

`token_budget` 明确定义为 Prompt + Completion 的总预算。请求前执行以下步骤：

```text
estimated_prompt =
    tool_schema_tokens_estimated
    + conversation_history_tokens_estimated
    + tool_result_tokens_estimated

safety_margin = max(256, ceil(token_budget * 5%))
available_completion =
    token_budget - actual_tokens_used - estimated_prompt - safety_margin
```

- `available_completion < 128` 时不发起请求。
- `max_tokens` 设为 `min(MAX_TOKENS, available_completion)`，已扣除 Prompt 估算和安全余量。
- Prompt Token 已超过剩余预算时，不发起请求。
- 预算为 0 时不发起请求。
- 每次请求记录：
  `estimated_prompt_tokens`、`tool_schema_tokens_estimated`、
  `conversation_history_tokens_estimated`、`tool_result_tokens_estimated`、
  `safety_margin_tokens`、`available_completion_tokens` 和 `request_max_tokens`。
- 请求后只使用 Provider 返回的真实 usage 统计 Prompt、Completion 和 Total Token。
- 真实 Total Token 超限时：
  - `budget_overrun_tokens > 0`
  - `budget_exceeded=true`
  - `stop_reason=token_budget_exceeded`
  - 在当前响应后立即停止，不继续执行工具调用
  - `_finalize_with_budgets()` 追加失败的 `token_budget` required Oracle 检查
- Provider 未返回 usage 时停止工具循环，记录 `token_usage_missing`；
  历史或缺少 usage 的记录不会被默认判为预算合规。
- Runner 和 metrics 写入：
  `budget_enforcement_mode`、`estimated_prompt_tokens`、`safety_margin_tokens`、
  `actual_total_tokens`、`budget_overrun_tokens`、`budget_exceeded`。
- 未提高任何现有实验预算。

### 11.5 Token 估算精度与限制

- 当前环境未安装 Provider 原生 tokenizer，`tiktoken=False`。
- 本轮没有增加 tokenizer 依赖，使用显式降级模式 `estimated_preflight`。
- Provider/Model 使用不同保守字符比：
  - DeepSeek：2.8 chars/token
  - Qwen/DashScope：2.5 chars/token
  - OpenAI/GPT：3.8 chars/token
  - Unknown：2.5 chars/token
- 每个消息额外计入 8 Token 结构开销；工具 Schema 按序列化 JSON 估算。
- 记录字段明确写入 `reliable_tokenizer=false` 和限制说明。
- 该机制是保守请求前门控，**不是绝对精确硬预算**。实际 Provider Tokenizer
  仍可能产生估算偏差；偏差必须由请求后的真实 usage 校验和超额终止兜底。

### 11.6 Token 效率分析

历史 E07/E09 可恢复的 Token 数据如下：

| 实验 | Prompt | Completion | Total |
|---|---:|---:|---:|
| E07 run01 | 166490 | 3218 | 169708 |
| E07 run02 | 157185 | 3103 | 160288 |
| E09 run01 | 39988 | 1271 | 41259 |
| E09 run02 | 37094 | 1403 | 38497 |
| E09 run03 | 66737 | 1847 | 68584 |
| E09 run04 | 69200 | 2010 | 71210 |

- 9 个 MCP 工具 Schema 序列化约 3858 字符；按 DeepSeek 降级估算约 1378 Prompt Token。
- 历史记录保存了实际 Prompt/Completion/Total，但未保存逐请求 Tool Schema、
  对话历史和 Tool Result 分项估算；新实现已写入 `token_estimation.preflight_requests`
  与每次 request 记录。
- 当前工具 Schema 在每轮请求中重复发送；完整消息历史持续增长，Tool Result
  最大截断为 12000 字符。仍存在重复上下文和长工具结果带来的 Prompt Token 成本。
- 本轮**没有实现** Metadata 缓存、工具 Schema 缓存、上下文压缩或 Tool Result 摘要；
  因此不能宣称已完成 Token 成本优化。本轮完成的是预算门控和可观测性。

### 11.7 新增与更新测试

Provenance 测试覆盖：

1. `Provenance.computation()` 输出 `offline`。
2. computation Provenance 通过统一验证。
3. computation + mock observation 同时保留。
4. SkillResult 序列化保留 Provenance。
5. `get_scene_state` 正确 Provenance 通过。
6. `get_scene_state` 错误环境枚举拒绝。
7. `execution.*` 引用校验不退化。
8. simulation/hardware 不被映射为 offline。
9. E07 Oracle 与记录级 Provenance 返回相同结果。

Token 预算测试覆盖：

1. Prompt 超过剩余预算时不发请求。
2. Prompt + 安全余量 + Completion 计算正确。
3. 实际 Token 超限后不继续调用工具。
4. Token 超限时最终状态不能 passed。
5. 零预算不请求。
6. 并发实验预算互不污染。
7. tokenizer 不可用时显式降级。
8. metrics 与原始 API usage 一致。
9. 缺少 usage 时不能默认通过；Provider 无 usage 时停止工具循环。

### 11.8 实际测试结果

最终合并测试包含项目 `tests` 全量回归与 9 个 v1.3 专项模块：

```text
Ran 949 tests in 64.504s
OK
FINAL_FIX_EXIT_CODE=0
```

| 指标 | 结果 |
|---|---:|
| 总测试 | 949 |
| 通过 | 949 |
| 失败 | 0 |
| 错误 | 0 |
| 跳过 | 0 |
| 退出码 | 0 |

日志和摘要：

- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_fix_test.log`
- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_fix_summary.json`

### 11.9 修改文件清单

源代码：

- `core/skill_result.py`
- `llm_mcp_experiments/v13/provenance.py`
- `llm_mcp_experiments/verifier.py`
- `llm_mcp_experiments/llm_agent.py`
- `llm_mcp_experiments/v13/runner.py`
- `llm_mcp_experiments/v13/metrics.py`

测试：

- `tests/unit/test_core.py`
- `llm_mcp_experiments/test_v13_provenance.py`
- `llm_mcp_experiments/test_v13_oracle.py`
- `llm_mcp_experiments/test_v13_budget.py`

记录：

- `docs/LLM_MCP_v1.3整改实施记录.md`
- 本轮 final-fix 测试日志与摘要

### 11.10 尚未解决的问题

- 指定 ZIP 不在当前可访问目录，无法重新验证任务给出的 SHA-256。
- 未接入 Provider 原生 tokenizer；总预算只能保证保守 Preflight 加真实 usage 事后校验，
  不能宣称绝对精确硬预算。
- 历史 E07 run02 仍保留原 Provenance 枚举问题；没有改写历史记录，也没有重跑正式 LLM 实验。
- 未实现 Metadata/工具 Schema 缓存、上下文压缩或 Tool Result 摘要，Token 成本仍有下降空间。
- 本轮仅完成代码和离线回归，后续应由独立执行智能体决定是否新增正式 run 复验。

## 11. v1.3 最终整改：Provenance 根因、验证统一与 Token 上下文（2026-12-10）

本轮只修复代码、测试与记录；**未执行任何正式实验**，未覆盖 E07 run03，未修改历史 33 次记录或旧 Oracle 结果，未提高 200000 Token 预算，未执行 Git commit。

### 11.1 R-01 根因修复

根因不是 `Provenance.computation()`，而是 `runtime/executor/context.py` 的
`SkillContext.provenance()` 对计算类技能直接构造
`validation_environment="computation"`。

修复：

- 计算分支改为调用 `Provenance.computation(observation_source=..., adapter_type=..., adapter_source=...)`；
- 保留 `task_simulated` 分支（mock / task_state_simulation）；
- 保留 `controller` 分支（mock→mock_scene、simulation→simulation、hardware→hardware）；
- Mock 只保留为 `observation_source` / `adapter_source`，不把执行来源改成 mock。

修复后真实 `perception.get_scene_state` 的 Context Provenance：

```text
execution_source=computation
observation_source=mock
adapter_source=mock
validation_environment=offline
```

### 11.2 validate_record 与 Oracle 统一

`v13/provenance.py` 新增统一提取/合并逻辑，支持：

1. TaskRecord 对象；2. to_dict()；3. `execution_steps`；4. `executions`；
5. `agent.execution_steps`；6. `agent.executions`；7. 实验 JSON 顶层 `executions`。

同时读取 `mode` 与 `environment.execution_mode`；空字段不会遮蔽其他位置的有效证据；
重复步骤按 `index/run_id/context_id/skill_id` 合并，provenance 更完整者优先；
冲突 provenance、重复 index 冲突会显式报告，不静默选择。

`verifier.oracle_e07()` 改为调用 `validate_record(evidence)`，不再单独使用
`validate_action_steps(executions)`。对 E07 run03：

```text
validate_record(payload) == oracle_e07.provenance_valid.actual
```

两者均报同一条 `get_scene_state` 环境不匹配，Oracle 为 failed。

### 11.3 Token 上下文优化

`llm_agent.py` 新增 `compact_tool_result_for_llm()`，只压缩发给 LLM 的 tool 消息：

- 保留 skill_id / run_id / context_id / status / outputs / error / provenance / verification；
- Metadata 仅保留输入输出、scope、前置/不支持条件、成功判据，去掉公式与示例；
- Trace 仅保留步骤骨架，不重复大输入输出；
- 原始 MCP 返回值完整保留在 `run.tool_calls` 与 `MCPCallAuditor`，不修改原始对象。

以 E07 run03 的 32 条工具结果为静态对照（不重跑）：

| 指标 | 旧消息（12000 字符上限） | 压缩后 | 变化 |
|---|---:|---:|---:|
| 总字符 | 64138 | 26265 | -59.05% |
| get_skill_metadata | 16654 | 9342 | -43.9% |
| get_execution_trace | 16561 | 2067 | -87.5% |
| execute_skill | 14383 | 10647 | -26.0% |
| list_skills | 13681 | 2809 | -79.5% |
| search_skills | 2390 | 931 | -61.0% |

注意：这是字符层面的静态重投影，不是重新运行 E07 的实际 Token 节省；
实际 Token 仍需未来真实 run 验证。预算保持 200000，继续使用 estimated_preflight；
无 Provider 原生 tokenizer，不能宣称绝对硬上限。

### 11.4 测试

- `test_v13_provenance.py` 新增真实 `SkillContext.provenance()` 回归 9 项
  （computation/offline、Mock 观察、task_state_simulation、controller+mock/simulation/hardware、
  observation 不一致、get_scene_state、序列化）与记录形状提取 10 项。
- `test_v13_oracle.py` 新增 validate_record 与 oracle_e07 一致性测试。
- `test_v13_budget.py` 新增工具结果压缩 5 项与压缩后技能组合 1 项。
- `test_v13_manifest.py` 改为真实一致性：33 次、E07 3 次、run03 failed/rejected、
  run02 原文件 SHA-256 不变、v1.3 rejected、phase 支持 final_acceptance。
- `tests/integration/test_source_and_context.py` 的原断言
  `validation_environment="computation"` 更新为 `"offline"`（行为修复导致的必要更新）。
- `test_v13_runner_deterministic.py` 新增凭据来源元数据测试。

测试结果：

- 关键 10 模块：162 项执行，162 通过，0 失败/错误/跳过，退出码 0；
- 全量 `python tests/run_tests.py`：1051 项执行，1051 通过，0 失败/错误/跳过，退出码 0。

日志：

- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_remediation_test.log`
- `..._final_remediation_summary.json`

### 11.5 运行证据元数据

`v13/runner.py` 的 `_environment()` 不再写死 `api_key_present=False`，改为记录：

- `live_llm_enabled`
- `credential_loaded`
- `credential_source`（environment / credentials_file / none）

只记录来源类别，不记录密钥本身；日志、JSON、JSONL 与异常均不含 API Key。

### 11.6 修改文件

- `runtime/executor/context.py`
- `llm_mcp_experiments/v13/provenance.py`
- `llm_mcp_experiments/verifier.py`
- `llm_mcp_experiments/llm_agent.py`
- `llm_mcp_experiments/v13/runner.py`
- `llm_mcp_experiments/test_v13_provenance.py`
- `llm_mcp_experiments/test_v13_oracle.py`
- `llm_mcp_experiments/test_v13_budget.py`
- `llm_mcp_experiments/test_v13_manifest.py`
- `llm_mcp_experiments/test_v13_runner_deterministic.py`
- `tests/integration/test_source_and_context.py`（断言随修复更新）
- `examples/experiments/manifest.schema.json`（phase 增加 final_acceptance；上一轮已更新）
- 本记录与两个测试日志文件

### 11.7 尚未解决的问题

- E07 run03 仍是历史失败记录，本轮未重跑；修复后的 Provenance 预期为 offline，
  但需独立执行者重新执行 E07 run04 才能获得新的正式证据。
- Token 压缩是静态对照，尚未在真实 run 中测量实际 Token 节省。
- 无 Provider 原生 tokenizer，预算仍为估算；不得声称绝对硬上限。
- v1.3 阶段验收仍为 rejected；在 E07 新 run 通过前不得进入 MuJoCo 阶段。
