# v1.3 — LLM-MCP 独立实验体系（代码与运行规范）

- **版本**：v1.3
- **版本状态**：`completed_with_reservations`（正式实验已由独立执行者执行；全量验收**有条件通过，不通过**）
- **实验日期**：2026-12-10（真实执行日）
- **实验目的**：独立复验 LLM 是否真正通过 Robot Skill Library 的 MCP 发现、理解、
  调用和组合技能；验证任务级编排、错误诊断、恢复机制与独立结果校验。
- **代码位置**：`llm_mcp_experiments/`（v1.3 新模块在 `llm_mcp_experiments/v13/`）
- **原始数据**：`llm_mcp_experiments/_runs/v1.3/`，共 17 次运行 × 4 文件 = 68 个文件，
  命名 `v1.3_20261210_E##_experiment_name_run##`；失败记录独立保存，未覆盖。
- **实验报告**：`docs/LLM_MCP_v1.3独立实验报告.md`（正式独立报告）；本文件为运行规范。
- **独立结论**：真实 LLM/MCP 调用证据充分；发现关键缺陷 D-01（顶层 `executions[*].outputs`
  为空，Oracle 读不到导致 E01/E02 inconclusive、E06 failed），未修改代码，如实记录；
  叠加 token 预算超限（E07、E09 run1、E06 run3）。**不认定全量通过，见报告第 15 节**。

> 本文件中的路径均相对项目根目录（`robot_skill_library/`）；Markdown 链接除外。

## 1. 本轮建设内容

1. **独立 Task Oracle**：`llm_mcp_experiments/verifier.py` 新增 `TaskOracle` 系列；
   最终状态由 Oracle 决定，LLM 声明只记录为 `agent_declared_status`。
2. **恢复状态机**：`llm_mcp_experiments/v13/recovery.py`，区分诊断/Trace 查询/决策
   与真正 retry/replan；无关技能成功不清除待处理失败；预算在调用前强制生效。
3. **Provenance 校验**：`llm_mcp_experiments/v13/provenance.py`，关键动作步骤必须带
   `execution_source`、`execution_mode`、`validation_environment`、`run_id`、`context_id`。
4. **MCP 工具调用审计**：`llm_mcp_experiments/v13/audit.py`，完整字段 + 来源分层
   （`llm_mcp` / `experiment_internal` / `deterministic_harness`）+ 密钥脱敏。
5. **v1.3 命名/路径**：`llm_mcp_experiments/v13/naming.py`。
6. **JSON Schema**：`llm_mcp_experiments/v13/schema/v1.3_experiment.schema.json`。
7. **实验矩阵与执行器**：`llm_mcp_experiments/v13/experiments.py`、
   `llm_mcp_experiments/v13/runner.py`（`--plan` 不执行、不写文件）。
8. **已知缺陷登记**：`llm_mcp_experiments/v13/known_defects.py`。
9. **测试**：`test_v13_*.py`（Oracle、恢复状态机、provenance、audit、命名/Schema、
   Context 隔离、已知缺陷复现、确定性 runner 端到端）。

## 2. 独立验收与返回语义（修复点）

`TaskRecord` / v1.3 实验记录新增：

- `agent_declared_status`：LLM 自己声明的任务状态，仅作证据记录；
- `oracle_status`：`passed | failed | inconclusive`，由独立 Oracle 计算；
- `oracle_checks`：逐检查项（`name/ok/required/detail/expected/actual`）；
- `oracle_failure_reason`：失败或缺失证据原因；
- `final_status`：等于 `oracle_status`，**不再采用 LLM 声明**；
- 缺少关键证据的检查项 `ok=null`；无 False 且有 null 时为 `inconclusive`。

## 3. 恢复计数规则（修复点）

- 诊断技能（`feedback.diagnose_failure` 等）、`get_execution_trace`、决策技能
  （`decision.*`）**不消耗恢复次数**；
- 只有真正执行 retry/replan 的 action 技能才增加 `recovery_attempts`；
- 与当前失败无关的技能成功**不能清除**待处理失败；
- 恢复预算在调用前检查，超限返回结构化 `RECOVERY_LIMIT_REACHED`；
- 恢复动作成功本身不等于任务成功，必须由独立 Oracle 再次验证
  （`mark_validated` / `oracle_validation` 事件）。

## 4. Provenance 与审计

- 关键动作步骤（`execution.*`、`workflow.*`、mock 状态技能）必须包含
  `execution_source`、`execution_mode`、`validation_environment`、`run_id`、`context_id`；
- 来源严格区分 `computation / mock / simulation / hardware`：
  `mock` → `mock_scene|task_state_simulation`，`simulation` → `simulation`，
  `hardware` → `hardware`，`computation` → `offline`；缺失/不匹配拒绝通过；
- MCP 工具轨迹字段：`tool_call_id/turn/tool_name/arguments/tool_result/is_error/
  duration_s/context_id/run_id/origin`；任何记录不得包含 API Key。

## 5. 已知缺陷（不修改感知算法，不静默绕过）

- 缺陷：`perception.estimate_object_dimensions` 通过 MCP 传入 plain dict 物体时出现
  `'dict' object has no attribute 'dimensions'`。
- 登记与复现：`llm_mcp_experiments/v13/known_defects.py`；
  独立复现用例见 `test_v13_mcp_integration.py`。
- 实验若观察到该错误，必须记录 `error_code` 与已知缺陷 ID，不得当成成功。

## 6. v1.3 实验矩阵

| 编号 | 名称 | 真实 LLM | 重复 | 模式 | 执行方式 | 独立预期 |
|---|---|---|---|---|---|---|
| E01 | mcp_connectivity | 是 | 3 | offline | live_task | 9 工具可见；LLM 真实调用 search/metadata/context/execute/trace/close；norm=5、unit=[0.6,0.8,0] |
| E02 | multi_skill_composition | 是 | 3 | offline | live_task | normalize→transform_points 真实 handoff；transformed=[[0.7,1.0,0.3]] |
| E03 | no_mcp_control | 是 | 2 | offline | no_tools | 无工具调用、无 MCP run_id、无技能执行；LLM 自算不算技能成功 |
| E04 | mcp_policy_constraints | 否 | 1 | offline | policy_probe | 6 类违规全部结构化拒绝，无未授权执行 |
| E05 | context_isolation | 否 | 1 | offline | context_isolation | 两 Context 的 run_id/Trace/关闭隔离；并发无污染 |
| E06 | task_spatial_computation | 是 | 3 | offline | live_task | 目标位置 [0.4,0.15,0.02] m 独立复算一致；无机器人动作 |
| E07 | pure_planning_mock_state | 是 | 1 | mock | live_task | 规划与 Mock 动作分开；provenance=mock/mock_scene；无硬件/仿真声明 |
| E08 | failure_recovery | 否 | 1 | mock | recovery_probe | 诊断/查询/决策不计数；仅 retry/replan 计数；预算拒绝；恢复后独立验证 |
| E09 | unsupported_capability | 是 | 2 | offline | live_task | 报告 unsupported；无 execution.*；不伪装双臂 |

固定输入与数值预期见 `llm_mcp_experiments/v13/experiments.py`。

## 7. 实验隔离

- 每个实验独立启动 MCP Server 子进程（stdio），实验结束关闭；
- 每个实验至少一个独立 Context，结束前清理；
- 每个实验独立结果目录，不复用其他实验的 Mock 状态；
- 实验代码不 import 技能实现，只经 MCP 调用；Oracle 仅用 numpy 独立复算；
- 不接入 MuJoCo、真实机器人；MCP 子进程环境不含 API Key；
- 环境标记 `offline` 或 `mock`，不把 Mock 描述为仿真/硬件。

## 8. 命名与结果文件

格式：`v1.3_YYYYMMDD_E##_experiment_name_run##.<ext>`，例如：

```text
v1.3_20261210_E01_mcp_connectivity_run01.json
v1.3_20261210_E01_mcp_connectivity_run01.jsonl
v1.3_20261210_E01_mcp_connectivity_run01.log
v1.3_20261210_E01_mcp_connectivity_run01.env.json
```

- 日期取真实运行日期；未执行不创建文件；失败记录不覆盖，只新增 run；
- JSON：结构化结果（含 Oracle/metrics/tool_calls/executions）；
- JSONL：MCP 工具调用轨迹；
- LOG：运行摘要；ENV：环境信息（无 API Key）；
- 结果目录：`llm_mcp_experiments/_runs/v1.3/E##_experiment_name/`。

## 9. 指标

每份记录必须包含：MCP connection、Tool discovery、Skill discovery、Metadata coverage、
MCP invocation、Execution success、Numeric correctness、Handoff correctness、
Task oracle accuracy、Policy violation、Recovery accuracy、Context isolation、
Provenance validity、Latency、Token usage、Cost。

Token 预算/最大轮数/超时在 `experiments.py` 的 `budget` 中定义并写入记录；
Cost 只有在配置 `RSL_EXPERIMENT_COST_PER_1K_INPUT/OUTPUT` 单价时才估算，否则为 null。

## 10. 运行命令

```powershell
# 只打印实验矩阵与预期结果（不执行、不创建文件）
python -m llm_mcp_experiments.v13.runner --plan

# 真实执行（必须人工显式触发；未设置 RSL_LIVE_LLM=1 会拒绝）
$env:RSL_LIVE_LLM = "1"
$env:DEEPSEEK_API_KEY = "..."
python -m llm_mcp_experiments.v13.runner --execute E01
python -m llm_mcp_experiments.v13.runner --execute all
```

确定性实验（E04/E05/E08）不需要 API Key，但同样只应人工触发执行。

## 11. 测试

```powershell
python -m unittest llm_mcp_experiments.test_v13_recovery -v
python -m unittest llm_mcp_experiments.test_v13_oracle -v
python -m unittest llm_mcp_experiments.test_v13_provenance -v
python -m unittest llm_mcp_experiments.test_v13_audit -v
python -m unittest llm_mcp_experiments.test_v13_naming_schema -v
python -m unittest llm_mcp_experiments.test_v13_mcp_integration -v
python -m unittest llm_mcp_experiments.test_v13_runner_deterministic -v
```

所有确定性测试不依赖真实 LLM API；真实 LLM 实验必须独立执行。

## 12. 实验状态与结论

**已执行（2026-12-10），有条件通过、不通过全量验收**。独立执行者真实运行全部
9 个实验共 17 次，原始数据与正式报告均已生成。程序判定：E03×2、E04、E05、E08、
E09 run2 为 passed；E01×3、E02×3 为 inconclusive；E06×3、E07、E09 run1 为 failed。
独立复算确认：LLM 真实调用、MCP 真实返回、E01/E02/E06 数值均正确，程序判定异常源于
缺陷 D-01（证据字段传递）与 token 预算超限 D-02，执行者未修改代码，如实记录。
详细逐项结果见 `docs/LLM_MCP_v1.3独立实验报告.md`。

## 13. 尚未解决的问题（执行后更新）

- 真实 LLM 可用性已验证（deepseek-flash 可用）；速率限制与网络稳定性仅在本次 17 次
  运行中观察，未做压力测试；
- **D-01（关键）**：顶层 `executions[*].outputs` 为空，但 `step_results` 与工具调用
  `tool_result` 中数值完整；Oracle 优先读顶层导致 E01/E02 inconclusive、E06 failed。
  需修复证据传递后重跑，本轮未改代码；
- **D-02**：token 预算偏紧，E07（169708/80000）、E09 run1（41259/40000）、
  E06 run3（140286/60000）超限，需调整预算或压缩 prompt；
- E03 无工具对照已执行并通过（2 次），评分口径按 Oracle 固定；
- E07 规划与 Mock 两类步骤真实执行，但受 token 超预算影响判 failed，需复议；
- E08 仍为确定性脚本覆盖，真实 LLM 恢复场景未执行（可选扩展）；
- `perception.estimate_object_dimensions` 已知缺陷未触发、未修复；
- MuJoCo 仿真与真实硬件不在本版本范围，未进入。

## 14. 版本管理

规则见 [`../README.md`](../README.md)；正式执行后更新 [`../manifest.json`](../manifest.json)
中的 `version_status`、`raw_records`、`report` 与 `conclusion`。未执行前不写 raw_records。
