# LLM-MCP v1.3 最终验收复核报告

- **复核性质**：智能体 A 整改后的独立最终验收
- **复核日期**：2026-12-10
- **项目版本**：v1.3
- **最终结论**：**accepted（正式验收通过）**
- **执行范围**：只新增 E07 run04；未重复 E01–E06、E08、E09 正式实验

## 1. 基线与环境

| 项 | 记录 |
|---|---|
| 任务指定 ZIP SHA-256 | `93e603c4fb83497bee106494d6c5def5d77b9071ed03b1c9f6f1ebe284355245` |
| ZIP 实际核验 | 当前项目根目录及相邻目录未找到指定 ZIP，无法重新计算该哈希 |
| Git commit | `6910d0ea75a39f8c70de68b58ddfad5ee3d192aa` |
| Python | 3.12.0 |
| openai | 2.26.0 |
| mcp | 1.26.0 |
| numpy | 2.2.4 |
| jsonschema | 4.26.0 |
| LLM Provider / Model | DeepSeek / `deepseek-flash`，temperature 0.3，thinking disabled |
| MCP Server | Robot Skill Library 1.26.0，protocol 2025-11-25，9 工具 |
| 工作区 | dirty，包含未提交整改；本轮未 commit |
| 凭据 | 真实凭据可加载；记录未保存 Key 内容 |

## 2. 指定测试

实际执行任务列出的 10 个模块：

```text
Ran 163 tests in 31.661s
OK
FINAL_REVALIDATION_TEST_EXIT_CODE=0
```

| 指标 | 结果 |
|---|---:|
| 实际发现 | 163 |
| 实际执行 | 163 |
| 通过 | 163 |
| 失败 | 0 |
| 错误 | 0 |
| 跳过 | 0 |
| 退出码 | 0 |

日志与摘要：

- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_revalidation.log`
- `llm_mcp_experiments/_runs/v1.3/test_reports/v1.3_20261210_final_revalidation.json`

此前三个 Manifest 失败全部解决：

- `test_runs_index_matches_disk`
- `test_registered_counts_match_plan`
- `test_acceptance_status_fields`

同步后的 Manifest 为 34 次运行，磁盘 JSON 与索引一一对应。

## 3. E07 run03 只读核验

文件：

`llm_mcp_experiments/_runs/v1.3/E07_pure_planning_mock_state/v1.3_20261210_E07_pure_planning_mock_state_run03.json`

| 项 | 值 |
|---|---|
| SHA-256 | `409d7f4288f807f575185a37c1b77e28587ca3e054b56c4dd3452dfcab1aebe1` |
| 原始 Oracle | failed |
| 原始 final_status | failed |
| 修改状态 | 未修改 |

新校验器对同一个顶层实验 JSON 得到：

```text
validate_record(payload)
==
oracle_e07(payload).provenance_valid.actual
==
[
  "step[0] perception.get_scene_state:
   validation_environment='computation'
   does not match execution_source='computation'"
]
```

因此旧问题能够被识别，记录级校验和 Oracle 对同一输入一致。run03 的 Oracle 仍为 failed，历史文件哈希未变化。

## 4. SkillContext Provenance

整改后的 `runtime/executor/context.py` 对计算类技能调用：

```text
Provenance.computation(
    observation_source=...,
    adapter_type=...,
    adapter_source=...
)
```

实际结果为：

```text
execution_source=computation
execution_mode=computation
validation_environment=offline
observation_source=mock       # 仅在确有 Mock 观测时
adapter_source=mock           # 仅在确有 Mock Adapter 时
```

Mock 观测和 Mock Adapter 不会被提升为 computation，也不会被伪装成 simulation/hardware。相关真实 SkillContext 测试全部通过。

## 5. Token 上下文优化

`compact_tool_result_for_llm()` 只压缩发送给 LLM 的 tool message：

- 保留 `skill_id/run_id/context_id/status/outputs/error/provenance/verification`；
- Metadata 保留输入输出、范围、不支持条件和成功判据，去除公式与示例；
- Trace 只保留步骤骨架；
- 原始 MCP 返回仍完整保存在 `tool_calls` 和审计 JSONL 中；
- 不修改原始结果对象。

使用 E07 run03 的 32 个历史工具结果做只读静态重投递：

| 工具 | 原字符 | 压缩后 | 减少 |
|---|---:|---:|---:|
| 合计 | 64138 | 26265 | **59.05%** |
| list_skills | 13681 | 2809 | 79.47% |
| search_skills | 2390 | 931 | 61.05% |
| get_skill_metadata | 16654 | 9342 | 43.91% |
| create_context | 395 | 395 | 0% |
| execute_skill | 14383 | 10647 | 25.98% |
| get_execution_trace | 16561 | 2067 | 87.52% |
| close_context | 74 | 74 | 0% |

该数据是字符级静态对照，不是虚拟 Token 声称。真实效果由 E07 run04 验证。

## 6. E07 run04

运行文件均位于规定目录：

- `llm_mcp_experiments/_runs/v1.3/E07_pure_planning_mock_state/v1.3_20261210_E07_pure_planning_mock_state_run04.json`
- `.jsonl`
- `.log`
- `_env.json`
- `_oracle.json`

执行条件：

- 真实 DeepSeek LLM API；
- 真实 MCP stdio Server；
- 显式 `--mode mock`；
- 独立 `MockRobotAdapter` / Mock backend；
- 独立 Context；
- 独立 E07 Oracle；
- 固定 `token_budget=200000`。

### 6.1 Oracle

| 检查 | 结果 |
|---|---|
| planning_success | true |
| mock_execution_success | true |
| provenance_valid | true |
| no_hardware_simulation | true |
| plan_execution_separated | true |
| evidence_merge | true |
| timestamp budget | true |
| token_budget | true |
| turns_budget | true |
| **oracle_status / final_status** | **passed** |

### 6.2 Token

| 项 | 值 |
|---|---:|
| Prompt Token | 171361 |
| Completion Token | 3910 |
| Total Token | 175271 |
| 预算 | 200000 |
| 超预算 | 0 |
| Turns | 17 / 30 |
| 实际耗时 | 30.283 s / 300 s |
| stop_reason | final |

最后一次预检 Prompt 估算 18237 Token，其中 Tool Schema 1378、对话历史 3485、Tool Result 13374；安全余量 10000 Token。实际 total 低于预算并正常结束。

### 6.3 动作语义

- 规划链执行 7 步，全部为 computation / offline。
- 显式 Mock 动作调用 `execution.grasp`，provenance 为 `mock/mock_scene`。
- 该 Mock 动作实际返回 `failed`，原因是末端与目标物体距离 0.3808 m，超过 0.05 m Mock 容差。
- Oracle 的 `mock_execution_success=true` 表示存在结构合法、来源正确的显式 Mock 动作；不表示抓取在物理上成功。
- 未声称 MuJoCo simulation 或真实硬件执行，`no_mujoco=true`、`no_real_hardware=true`。

## 7. 原始证据一致性

- JSON 与 JSONL 均为 34 条工具调用，`tool_call_id` 顺序一致。
- run04 JSON SHA-256：`a89cd67ec60b785fbf880bec1b1233cfa9b4636b090aed7fd4452b0004475bb5`
- run04 JSONL SHA-256：`d7d1c20889be3ec9fde8decc0566c0e465bc90fc5c29cda7bcd1b51608cf5d0e`
- 独立重算 Oracle 与 run04 内嵌 Oracle 检查一致。
- 1 个 Context、8 个 run_id；无跨实验 Context 混用。
- 未检测到 `sk-` API Key 泄露。
- 未修改 run01、run02、run03 的 JSON、JSONL、LOG 或 Oracle。

## 8. Manifest 与 README

- v1.3 运行总数：**34**。
- E07 运行：run01/run02 历史，run03 failed/rejected，run04 passed/accepted。
- v1.3 `version_status=completed`。
- v1.3 `acceptance_status=accepted`。
- `examples/README.md`、`examples/experiments/README.md`、
  `examples/experiments/v1.3/README.md` 已同步 34 次与正式通过状态。
- Manifest Schema 与磁盘全量一致性测试通过。

## 9. 最终验收结论

以下条件全部满足：

1. SkillContext Provenance 正确。
2. `validate_record` 与 E07 Oracle 对同一 JSON 一致。
3. Manifest 全部测试通过。
4. Token 上下文优化通过测试并由真实 run 验证。
5. E07 run04 独立 Oracle passed。
6. 没有 Mock 冒充 Simulation。
7. 没有硬件虚假执行声明。
8. 34 次原始记录完整，历史失败未被删除。
9. 指定关键测试全部实际执行。
10. README、Manifest、报告状态一致。

**最终结论：v1.3 accepted，正式验收通过。**

尚存限制：

- 指定 ZIP 不可得，无法复算任务给出的 ZIP SHA-256。
- 仍无 Provider 原生 tokenizer，预算模式为 `estimated_preflight`，不宣称绝对精确硬预算。
- 本轮未做压力测试、MuJoCo 仿真或真实硬件验证。
- 已知 `perception.estimate_object_dimensions` 缺陷未触发、未修复。

本轮完成后停止，不接入 MuJoCo，不修改机器人技能算法，不执行 Git commit。
